# vLLM DeepSeek V4.1 Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `benchmarks/kernels/benchmark_dsv41_mega_attn.py` | [#56935](https://github.com/vllm-project/vllm/pull/56935), [#61971](https://github.com/vllm-project/vllm/pull/61971), [#62633](https://github.com/vllm-project/vllm/pull/62633) |
| `recipes/models/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp.yaml` | no retained PR matched this path |
| `recipes/models/deepseek-ai/DeepSeek-V4-Flash.yaml` | no retained PR matched this path |
| `recipes/models/deepseek-ai/DeepSeek-V4-Pro.yaml` | no retained PR matched this path |
| `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` | [#62179](https://github.com/vllm-project/vllm/pull/62179), [#62534](https://github.com/vllm-project/vllm/pull/62534), [#62541](https://github.com/vllm-project/vllm/pull/62541), [#62561](https://github.com/vllm-project/vllm/pull/62561), [#62670](https://github.com/vllm-project/vllm/pull/62670), [#62713](https://github.com/vllm-project/vllm/pull/62713), [#62954](https://github.com/vllm-project/vllm/pull/62954), [#62971](https://github.com/vllm-project/vllm/pull/62971), [#63344](https://github.com/vllm-project/vllm/pull/63344), [#63560](https://github.com/vllm-project/vllm/pull/63560), [#63665](https://github.com/vllm-project/vllm/pull/63665), [#64589](https://github.com/vllm-project/vllm/pull/64589), ... (25 total) |
| `rust/src/chat/src/renderer/deepseek_v4/fixtures/test_input_1.json` | no retained PR matched this path |
| `rust/src/chat/src/renderer/deepseek_v4/fixtures/test_input_2.json` | no retained PR matched this path |
| `rust/src/chat/src/renderer/deepseek_v4/fixtures/test_input_developer_tools.json` | no retained PR matched this path |
| `rust/src/chat/src/renderer/deepseek_v4/fixtures/test_output_1.txt` | no retained PR matched this path |
| `rust/src/chat/src/renderer/deepseek_v4/fixtures/test_output_2.txt` | no retained PR matched this path |
| `rust/src/chat/src/renderer/deepseek_v4/fixtures/test_output_developer_tools.txt` | [#75493](https://github.com/vllm-project/vllm/pull/75493) |
| `rust/src/chat/src/renderer/deepseek_v4/fixtures/tool_search_references.txt` | no retained PR matched this path |
| `rust/src/chat/src/renderer/deepseek_v4/mod.rs` | [#56208](https://github.com/vllm-project/vllm/pull/56208), [#56366](https://github.com/vllm-project/vllm/pull/56366), [#70271](https://github.com/vllm-project/vllm/pull/70271) |
| `rust/src/chat/src/renderer/deepseek_v4/tests.rs` | [#56593](https://github.com/vllm-project/vllm/pull/56593), [#75493](https://github.com/vllm-project/vllm/pull/75493) |
| `rust/src/chat/src/renderer/deepseek_v41/fixtures/test_output_1.txt` | [#56208](https://github.com/vllm-project/vllm/pull/56208), [#58316](https://github.com/vllm-project/vllm/pull/58316) |
| `rust/src/chat/src/renderer/deepseek_v41/fixtures/test_output_2.txt` | [#56208](https://github.com/vllm-project/vllm/pull/56208), [#58316](https://github.com/vllm-project/vllm/pull/58316) |
| `rust/src/chat/src/renderer/deepseek_v41/fixtures/test_output_developer_tools.txt` | [#56208](https://github.com/vllm-project/vllm/pull/56208), [#58316](https://github.com/vllm-project/vllm/pull/58316), [#75493](https://github.com/vllm-project/vllm/pull/75493) |
| `rust/src/chat/src/renderer/deepseek_v41/fixtures/tool_search_references.txt` | no retained PR matched this path |
| `rust/src/chat/src/renderer/deepseek_v41/mod.rs` | [#56208](https://github.com/vllm-project/vllm/pull/56208), [#56366](https://github.com/vllm-project/vllm/pull/56366), [#70271](https://github.com/vllm-project/vllm/pull/70271) |
| `rust/src/chat/src/renderer/deepseek_v41/tests.rs` | [#56208](https://github.com/vllm-project/vllm/pull/56208), [#56366](https://github.com/vllm-project/vllm/pull/56366), [#56593](https://github.com/vllm-project/vllm/pull/56593), [#58316](https://github.com/vllm-project/vllm/pull/58316), [#62200](https://github.com/vllm-project/vllm/pull/62200), [#70271](https://github.com/vllm-project/vllm/pull/70271), [#74951](https://github.com/vllm-project/vllm/pull/74951), [#75493](https://github.com/vllm-project/vllm/pull/75493) |
| `rust/src/chat/tests/grammar_replay/DeepSeek-V4-Flash.txt` | no retained PR matched this path |
| `rust/src/chat/tests/grammar_replay/DeepSeek-V4.1-Flash.txt` | no retained PR matched this path |
| `rust/src/parser/src/reasoning/deepseek_v4.rs` | no retained PR matched this path |
| `rust/src/parser/src/tool/deepseek_dsml/deepseek_v4.rs` | no retained PR matched this path |
| `rust/src/parser/src/tool/deepseek_dsml/deepseek_v41.rs` | [#56208](https://github.com/vllm-project/vllm/pull/56208) |
| `rust/src/parser/src/tool/deepseek_dsml/deepseek_v41/tests.rs` | [#56208](https://github.com/vllm-project/vllm/pull/56208) |
| `tests/distributed/test_deepseek_v41_multimodal_pcp.py` | [#64435](https://github.com/vllm-project/vllm/pull/64435) |
| `tests/evals/gsm8k/configs/DeepSeek-V4-Flash-DSpark-AITER-TEP4.yaml` | no retained PR matched this path |
| `tests/evals/gsm8k/configs/DeepSeek-V4-Flash-DSpark-FP8-TP4-ROCm.yaml` | no retained PR matched this path |
| `tests/evals/gsm8k/configs/DeepSeek-V4-Flash-DSpark-confidence-TEP4.yaml` | no retained PR matched this path |
| `tests/evals/gsm8k/configs/DeepSeek-V4-Flash-EPLB-TEP4.yaml` | no retained PR matched this path |
| `tests/evals/gsm8k/configs/DeepSeek-V4-Flash-NVFP4.yaml` | no retained PR matched this path |
| `tests/evals/gsm8k/configs/DeepSeek-V4-Pro-NVFP4.yaml` | no retained PR matched this path |
| `tests/evals/gsm8k/configs/DeepSeek-V4.1-Flash-NVFP4-DSpark-TP4.yaml` | [#59655](https://github.com/vllm-project/vllm/pull/59655), [#61530](https://github.com/vllm-project/vllm/pull/61530), [#61763](https://github.com/vllm-project/vllm/pull/61763) |
| `tests/evals/gsm8k/configs/moe-refactor/DeepSeek-V4-Flash-deepgemm-mega-moe.yaml` | no retained PR matched this path |
| `tests/kernels/attention/test_deepseek_v41_combine_topk_swa_warmup.py` | [#64001](https://github.com/vllm-project/vllm/pull/64001) |
| `tests/kernels/attention/test_rocm_dsv41_indexer_shardq.py` | [#65555](https://github.com/vllm-project/vllm/pull/65555) |
| `tests/kernels/models/amd/dsv41_largestep_reference.py` | [#68033](https://github.com/vllm-project/vllm/pull/68033) |
| `tests/kernels/models/amd/test_dsv41_gfx942_cand_logits.py` | [#60731](https://github.com/vllm-project/vllm/pull/60731) |
| `tests/kernels/models/amd/test_dsv41_gfx942_decode_meta.py` | [#60731](https://github.com/vllm-project/vllm/pull/60731), [#67365](https://github.com/vllm-project/vllm/pull/67365), [#71560](https://github.com/vllm-project/vllm/pull/71560) |
| `tests/kernels/models/amd/test_dsv41_gfx942_draft_lm_head.py` | [#60731](https://github.com/vllm-project/vllm/pull/60731), [#64532](https://github.com/vllm-project/vllm/pull/64532) |
| `tests/kernels/models/amd/test_dsv41_gfx942_fused_markov.py` | [#60731](https://github.com/vllm-project/vllm/pull/60731), [#63891](https://github.com/vllm-project/vllm/pull/63891), [#72155](https://github.com/vllm-project/vllm/pull/72155) |
| `tests/kernels/models/amd/test_dsv41_gfx942_sparse_indexer.py` | [#60731](https://github.com/vllm-project/vllm/pull/60731) |
| `tests/kernels/models/amd/test_dsv41_gfx942_topk.py` | [#60731](https://github.com/vllm-project/vllm/pull/60731), [#67936](https://github.com/vllm-project/vllm/pull/67936) |
| `tests/kernels/models/amd/test_dsv41_largestep_moe.py` | [#68033](https://github.com/vllm-project/vllm/pull/68033), [#72065](https://github.com/vllm-project/vllm/pull/72065), [#74922](https://github.com/vllm-project/vllm/pull/74922) |
| `tests/kernels/models/amd/test_dsv41_mono_gfx942.py` | [#60731](https://github.com/vllm-project/vllm/pull/60731), [#63816](https://github.com/vllm-project/vllm/pull/63816), [#67540](https://github.com/vllm-project/vllm/pull/67540), [#74922](https://github.com/vllm-project/vllm/pull/74922) |
| `tests/kernels/models/amd/test_dsv41_mxfp8_input_fusion.py` | [#67906](https://github.com/vllm-project/vllm/pull/67906) |
| `tests/kernels/test_deepseek_v4_cpu_kernels.py` | no retained PR matched this path |
| `tests/kernels/test_deepseek_v4_xpu_qnorm_rope_large_batch.py` | no retained PR matched this path |
| `tests/kernels/test_dsv41_mega_attn_layouts.py` | [#56935](https://github.com/vllm-project/vllm/pull/56935), [#60064](https://github.com/vllm-project/vllm/pull/60064), [#60118](https://github.com/vllm-project/vllm/pull/60118) |
| `tests/kernels/test_fused_deepseek_v4_qnorm_rope_kv_insert.py` | [#56893](https://github.com/vllm-project/vllm/pull/56893), [#56935](https://github.com/vllm-project/vllm/pull/56935), [#61371](https://github.com/vllm-project/vllm/pull/61371), [#62632](https://github.com/vllm-project/vllm/pull/62632) |
| `tests/models/deepseek_v41/__init__.py` | [#61868](https://github.com/vllm-project/vllm/pull/61868) |
| `tests/models/deepseek_v41/amd/__init__.py` | no retained PR matched this path |
| `tests/models/deepseek_v41/amd/data/expert_counts_agentx_c1024.npz` | [#72383](https://github.com/vllm-project/vllm/pull/72383) |
| `tests/models/deepseek_v41/amd/mono/__init__.py` | no retained PR matched this path |
| `tests/models/deepseek_v41/amd/mono/test_primitives.py` | no retained PR matched this path |
| `tests/models/deepseek_v41/amd/test_amd_kernels_routes.py` | [#69415](https://github.com/vllm-project/vllm/pull/69415), [#72408](https://github.com/vllm-project/vllm/pull/72408), [#72621](https://github.com/vllm-project/vllm/pull/72621), [#75197](https://github.com/vllm-project/vllm/pull/75197) |
| `tests/models/deepseek_v41/amd/test_expert_placement.py` | [#72383](https://github.com/vllm-project/vllm/pull/72383) |
| `tests/models/deepseek_v41/nvidia/__init__.py` | [#61868](https://github.com/vllm-project/vllm/pull/61868) |
| `tests/models/deepseek_v41/nvidia/conftest.py` | [#66497](https://github.com/vllm-project/vllm/pull/66497) |
| `tests/models/deepseek_v41/nvidia/specialized_decode/__init__.py` | [#61868](https://github.com/vllm-project/vllm/pull/61868) |
| `tests/models/deepseek_v41/nvidia/specialized_decode/ampere/__init__.py` | [#66497](https://github.com/vllm-project/vllm/pull/66497) |
| `tests/models/deepseek_v41/nvidia/specialized_decode/ampere/reference.py` | [#66497](https://github.com/vllm-project/vllm/pull/66497), [#75813](https://github.com/vllm-project/vllm/pull/75813) |
| `tests/models/deepseek_v41/nvidia/specialized_decode/hopper/__init__.py` | [#66497](https://github.com/vllm-project/vllm/pull/66497) |
| `tests/models/deepseek_v41/nvidia/specialized_decode/hopper/test_indexer.py` | [#66497](https://github.com/vllm-project/vllm/pull/66497) |
| `tests/models/deepseek_v41/nvidia/specialized_decode/hopper/test_indexer_metadata.py` | [#66497](https://github.com/vllm-project/vllm/pull/66497) |
| `tests/models/deepseek_v41/nvidia/specialized_decode/hopper/test_selection.py` | [#66497](https://github.com/vllm-project/vllm/pull/66497), [#74658](https://github.com/vllm-project/vllm/pull/74658) |
| `tests/models/deepseek_v41/nvidia/specialized_decode/hopper/test_sparse_mla.py` | [#66497](https://github.com/vllm-project/vllm/pull/66497) |
| `tests/models/deepseek_v41/nvidia/specialized_decode/test_all_gather.py` | [#63921](https://github.com/vllm-project/vllm/pull/63921) |
| `tests/models/deepseek_v41/nvidia/specialized_decode/test_decode_topk.py` | [#63921](https://github.com/vllm-project/vllm/pull/63921), [#64364](https://github.com/vllm-project/vllm/pull/64364) |
| `tests/models/deepseek_v41/nvidia/specialized_decode/test_kernels.py` | [#61868](https://github.com/vllm-project/vllm/pull/61868), [#61869](https://github.com/vllm-project/vllm/pull/61869), [#63914](https://github.com/vllm-project/vllm/pull/63914), [#63921](https://github.com/vllm-project/vllm/pull/63921), [#65552](https://github.com/vllm-project/vllm/pull/65552) |
| `tests/models/deepseek_v41/nvidia/specialized_decode/test_layers.py` | [#61868](https://github.com/vllm-project/vllm/pull/61868), [#61869](https://github.com/vllm-project/vllm/pull/61869), [#63921](https://github.com/vllm-project/vllm/pull/63921) |
| `tests/models/deepseek_v41/nvidia/specialized_decode/test_metadata_graph_state.py` | [#66497](https://github.com/vllm-project/vllm/pull/66497), [#68005](https://github.com/vllm-project/vllm/pull/68005), [#74658](https://github.com/vllm-project/vllm/pull/74658) |
| `tests/models/deepseek_v41/nvidia/specialized_decode/test_numerics.py` | [#61868](https://github.com/vllm-project/vllm/pull/61868), [#61869](https://github.com/vllm-project/vllm/pull/61869), [#63914](https://github.com/vllm-project/vllm/pull/63914), [#63921](https://github.com/vllm-project/vllm/pull/63921) |
| `tests/models/deepseek_v41/nvidia/specialized_decode/test_sparse_mla_cute.py` | [#63921](https://github.com/vllm-project/vllm/pull/63921), [#64364](https://github.com/vllm-project/vllm/pull/64364) |
| `tests/models/deepseek_v41/nvidia/test_candidate_indexer.py` | [#65656](https://github.com/vllm-project/vllm/pull/65656) |
| `tests/models/deepseek_v41/nvidia/test_fused_markov.py` | [#64442](https://github.com/vllm-project/vllm/pull/64442) |
| `tests/models/deepseek_v41/nvidia/test_mhc_dispatch.py` | [#66497](https://github.com/vllm-project/vllm/pull/66497), [#74658](https://github.com/vllm-project/vllm/pull/74658), [#75813](https://github.com/vllm-project/vllm/pull/75813) |
| `tests/models/deepseek_v41/nvidia/test_mxfp4_marlin_padding.py` | [#66497](https://github.com/vllm-project/vllm/pull/66497) |
| `tests/models/deepseek_v41/nvidia/test_quantization.py` | [#66497](https://github.com/vllm-project/vllm/pull/66497), [#69446](https://github.com/vllm-project/vllm/pull/69446), [#74658](https://github.com/vllm-project/vllm/pull/74658), [#75813](https://github.com/vllm-project/vllm/pull/75813), [#75924](https://github.com/vllm-project/vllm/pull/75924) |
| ... | 336 more files omitted from table; all were used for git tracing. |

## PR Coverage Summary

- Git timeline checked through [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a) on 2026-12-26
- Git-traced PRs: 252
- Extra PRs preserved from existing docs: 1
- Total PRs in this document: 253
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-09-10 | [#56208](https://github.com/vllm-project/vllm/pull/56208) | merged | [Model][Frontend] Support DeepSeek-V4.1-Flash in Rust and Python frontends | `vllm/tokenizers/deepseek_v41_encoding.py`, `tests/tokenizers_/test_deepseek_v41.py`, `vllm/tokenizers/deepseek_v41.py` |
| 2026-09-10 | [#56228](https://github.com/vllm-project/vllm/pull/56228) | merged | [Model] DeepSeek-V4.1-Flash Model Definitions | `vllm/models/deepseek_v4_1/nvidia/model.py`, `vllm/models/deepseek_v4_1/amd/model.py`, `vllm/models/deepseek_v4_1/amd/vl_model.py` |
| 2026-09-11 | [#56214](https://github.com/vllm-project/vllm/pull/56214) | merged | [Model] Support DeepSeek-V4.1-Flash | `tests/models/test_deepseek_v4_mega_moe.py`, `tests/v1/attention/test_indexer_deepseek_v4_slot_mapping.py`, `vllm/model_executor/layers/quantization/utils/fp8_utils.py` |
| 2026-09-12 | [#56554](https://github.com/vllm-project/vllm/pull/56554) | merged | [DSV4.1] Remove compressor-aware image sentinel token padding | `vllm/transformers_utils/configs/deepseek_v41.py` |
| 2026-09-12 | [#56562](https://github.com/vllm-project/vllm/pull/56562) | merged | [Perf] Fuse DSV4.1 input metadata preparation with Triton | `tests/v1/attention/test_indexer_deepseek_v4_slot_mapping.py`, `vllm/v1/attention/backends/mla/indexer.py`, `vllm/v1/attention/ops/metadata.py` |
| 2026-09-12 | [#56599](https://github.com/vllm-project/vllm/pull/56599) | merged | [CI] Update DeepSeek V4.1 MegaMoE routing test | `tests/models/test_deepseek_v4_mega_moe.py` |
| 2026-09-14 | [#56299](https://github.com/vllm-project/vllm/pull/56299) | merged | [Bugfix][Frontend] Support Responses text types in DeepSeek V4.1 | `tests/tokenizers_/test_deepseek_v41.py`, `vllm/tokenizers/deepseek_v41.py` |
| 2026-09-14 | [#56513](https://github.com/vllm-project/vllm/pull/56513) | merged | [ROCm][DSV4.1][Perf] Fold the mHC post step into the delayed pre projection | `vllm/models/deepseek_v41/amd/model.py` |
| 2026-09-14 | [#56633](https://github.com/vllm-project/vllm/pull/56633) | merged | [Perf][DSv4.1] Fold the mHC post block into the delayed pre projection | `vllm/models/deepseek_v41/nvidia/model.py`, `vllm/models/deepseek_v41/nvidia/dspark.py` |
| 2026-09-14 | [#56741](https://github.com/vllm-project/vllm/pull/56741) | merged | [Refactor] Normalize DeepSeek V4.1 model package naming | `vllm/models/deepseek_v41/attention.py`, `vllm/models/deepseek_v41/amd/rocm.py`, `vllm/models/deepseek_v41/nvidia/engram.py` |
| 2026-09-14 | [#56366](https://github.com/vllm-project/vllm/pull/56366) | merged | [Bugfix][Rust Frontend][Multimodal] Align DeepSeek V4.1 and Kimi K3 media with rendered placeholders | `rust/src/chat/src/renderer/deepseek_v41/tests.rs`, `rust/src/chat/src/renderer/kimi_k3/tests.rs`, `rust/src/chat/src/renderer/mod.rs` |
| 2026-09-15 | [#56254](https://github.com/vllm-project/vllm/pull/56254) | merged | [DSA] Wire DeepGEMM sparse MQA logits into the DeepSeek V4.1 indexer | `vllm/models/deepseek_v41/attention.py`, `vllm/models/deepseek_v4/common/ops/fused_indexer_q.py`, `vllm/models/deepseek_v4/nvidia/ops/fused_indexer_q_cutedsl.py` |
| 2026-09-15 | [#56893](https://github.com/vllm-project/vllm/pull/56893) | merged | [Model][DSv4.1] Store the whole KV in MXFP8 (FlashMLA V4.1 record) | `vllm/models/deepseek_v41/common/ops/cache_utils.py`, `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py`, `vllm/models/deepseek_v4/nvidia/ops/dequant_gather_k_cutedsl.py` |
| 2026-09-15 | [#56903](https://github.com/vllm-project/vllm/pull/56903) | merged | [Perf][DSpark] Collapse DeepSeek-V4.1 draft states before SP all-gather | `vllm/models/deepseek_v41/nvidia/dspark.py` |
| 2026-09-15 | [#56962](https://github.com/vllm-project/vllm/pull/56962) | merged | [Perf][Kernel] Integrate Mega-mHC from DeepGEMM for DeepSeek V4.1 (reopen of #56255) | `vllm/models/deepseek_v41/nvidia/ops/mega_mhc.py`, `vllm/models/deepseek_v41/nvidia/model.py`, `vllm/models/deepseek_v41/nvidia/ops/__init__.py` |
| 2026-09-15 | [#56593](https://github.com/vllm-project/vllm/pull/56593) | merged | [Bugfix][Rust Frontend] Honor `add_generation_prompt` in DeepSeek V3.2/V4/V4.1 renderers | `rust/src/chat/src/renderer/deepseek_v4/tests.rs`, `rust/src/chat/src/renderer/deepseek_v41/tests.rs`, `rust/src/chat/src/renderer/deepseek_v32/tests.rs` |
| 2026-09-15 | [#56255](https://github.com/vllm-project/vllm/pull/56255) | closed | [DSv4.1] Integrate Mega-mHC from DeepGEMM | `vllm/models/deepseek_v4_1/nvidia/ops/mega_mhc.py`, `vllm/models/deepseek_v4_1/nvidia/model.py`, `vllm/models/deepseek_v4_1/nvidia/ops/__init__.py` |
| 2026-09-16 | [#56441](https://github.com/vllm-project/vllm/pull/56441) | merged | [Perf][DSpark] Add KV-only context insertion across V4.1 cache formats | `vllm/models/deepseek_v41/nvidia/dspark.py` |
| 2026-09-16 | [#56568](https://github.com/vllm-project/vllm/pull/56568) | merged | [Perf][DSV4.1] Pad shared experts for native MegaMoE fusion | `tests/models/test_deepseek_v4_mega_moe.py`, `vllm/models/deepseek_v4/nvidia/model.py` |
| 2026-09-16 | [#56935](https://github.com/vllm-project/vllm/pull/56935) | merged | [Model][DSv4.1] FlashMLA mega attention and the NVFP4 compressed KV cache | `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py`, `vllm/models/deepseek_v41/attention.py`, `vllm/models/deepseek_v41/common/ops/cache_utils.py` |
| 2026-09-16 | [#57152](https://github.com/vllm-project/vllm/pull/57152) | merged | [Bugfix][Model] Restore causal image SWA for DeepSeek V4.1 | `vllm/models/deepseek_v41/common/ops/cache_utils.py`, `vllm/models/deepseek_v41/nvidia/flashmla.py`, `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` |
| 2026-09-16 | [#57204](https://github.com/vllm-project/vllm/pull/57204) | merged | [Perf][DSV4.1] Remove MegaMoE padding and shared padding workaround | `tests/models/test_deepseek_v4_mega_moe.py`, `vllm/models/deepseek_v4/nvidia/model.py` |
| 2026-09-17 | [#56266](https://github.com/vllm-project/vllm/pull/56266) | merged | [DSv4.1] Integrate Mega-Gate from DeepGEMM | `tests/models/test_deepseek_v4_mega_moe.py`, `vllm/models/deepseek_v4/nvidia/model.py`, `vllm/models/deepseek_v4/nvidia/mtp.py` |
| 2026-09-17 | [#57432](https://github.com/vllm-project/vllm/pull/57432) | merged | [Bugfix][DSv4.1] Fix FlashInfer DSpark non-causal attention | `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` |
| 2026-09-18 | [#56227](https://github.com/vllm-project/vllm/pull/56227) | merged | [Feat][Model] Support encoder-side SWA-bounded replay for DeepSeek-V4.1-Flash | `vllm/models/deepseek_v41/nvidia/model_state.py`, `tests/models/test_deepseek_v41_replay_start.py`, `vllm/models/deepseek_v41/attention.py` |
| 2026-09-18 | [#57604](https://github.com/vllm-project/vllm/pull/57604) | merged | [Perf][DSV4.1] Optimize MegaMoE staging and NVFP4 cache gathers | `vllm/models/deepseek_v4/nvidia/ops/prepare_megamoe.py`, `tests/models/test_deepseek_v4_mega_moe.py`, `vllm/models/deepseek_v41/common/ops/cache_utils.py` |
| 2026-09-20 | [#56625](https://github.com/vllm-project/vllm/pull/56625) | merged | [DSV4.1] Add encoder cuda graph support for deepseek-v4.1-flash | `vllm/models/deepseek_v41/common/vl_cudagraph.py`, `vllm/models/deepseek_v4/common/vision.py`, `vllm/models/deepseek_v41/amd/vl_model.py` |
| 2026-09-20 | [#57434](https://github.com/vllm-project/vllm/pull/57434) | merged | [ROCm][DSv4.1][Perf] Reuse the decode topk ragged metadata across layers | `vllm/models/deepseek_v41/amd/rocm.py` |
| 2026-09-21 | [#57491](https://github.com/vllm-project/vllm/pull/57491) | merged | [ROCm][DSv4.1] Keep the Engram tables in host memory on ROCm | `vllm/models/deepseek_v41/amd/model.py` |
| 2026-09-21 | [#57603](https://github.com/vllm-project/vllm/pull/57603) | merged | [Perf][DSV4.1] Overlap mHC coefficients for small TP batches | `vllm/models/deepseek_v41/nvidia/ops/mhc.py`, `vllm/models/deepseek_v41/nvidia/model.py`, `vllm/models/deepseek_v41/nvidia/ops/mega_mhc.py` |
| 2026-09-21 | [#57643](https://github.com/vllm-project/vllm/pull/57643) | merged | [Perf][DSV4.1] Fuse TP all-reduce with mHC input preparation | `vllm/models/deepseek_v41/nvidia/ops/mhc.py`, `vllm/models/deepseek_v41/nvidia/ops/mega_mhc.py`, `vllm/models/deepseek_v41/nvidia/model.py` |
| 2026-09-21 | [#57874](https://github.com/vllm-project/vllm/pull/57874) | merged | [Bugfix][DSV4.1] Restrict mHC overlap to full CUDA graphs | `vllm/models/deepseek_v41/nvidia/ops/mega_mhc.py`, `vllm/models/deepseek_v41/nvidia/ops/mhc.py`, `vllm/models/deepseek_v41/nvidia/model.py` |
| 2026-09-21 | [#57906](https://github.com/vllm-project/vllm/pull/57906) | merged | [Bugfix][ROCm][DSv4.1] Disable SWA bounded replay on ROCm | `vllm/models/deepseek_v41/attention.py` |
| 2026-09-22 | [#57428](https://github.com/vllm-project/vllm/pull/57428) | merged | [Kernel][DSV4.1] Fuse MXFP8 wo_b GEMM with sequence-parallel reduce-scatter | `vllm/models/kimi_k3/nvidia/model.py`, `vllm/models/deepseek_v41/attention.py`, `vllm/models/deepseek_v41/nvidia/model.py` |
| 2026-09-22 | [#57435](https://github.com/vllm-project/vllm/pull/57435) | merged | [ROCm][DSv4.1][Perf] Fuse the inverse RoPE into the sparse decode reduce | `vllm/models/deepseek_v41/amd/rocm.py` |
| 2026-09-24 | [#58456](https://github.com/vllm-project/vllm/pull/58456) | merged | [ROCm][DSv4.1][Perf] Emit MXFP8 from the sparse decode reduce and run wo_a as a grouped FP8 GEMM | `vllm/models/deepseek_v41/amd/rocm.py` |
| 2026-09-25 | [#57679](https://github.com/vllm-project/vllm/pull/57679) | merged | [Perf][DSv4.1] Restore the fused query RMSNorm + MXFP8 quantization path | `vllm/models/deepseek_v41/common/ops/query_quant.py` |
| 2026-09-26 | [#57071](https://github.com/vllm-project/vllm/pull/57071) | merged | [Bugfix][ROCm] AMD-Quark mixed-precision DeepSeek-V4.1 support | `vllm/models/deepseek_v41/amd/vl_model.py`, `vllm/models/deepseek_v41/quant_config.py`, `vllm/models/deepseek_v4/quant_config.py` |
| 2026-09-26 | [#58316](https://github.com/vllm-project/vllm/pull/58316) | merged | [Bugfix][Frontend][Rust Frontend] Update DeepSeek V4.1 Flash reasoning effort mappings | `tests/tokenizers_/test_deepseek_v41.py`, `vllm/tokenizers/deepseek_v41_encoding.py`, `tests/tokenizers_/fixtures/deepseek_v41/test_output_1.txt` |
| 2026-09-26 | [#58499](https://github.com/vllm-project/vllm/pull/58499) | merged | [Bugfix][DSV4.1] Avoid host sync in ViT CUDA graph replay metadata | `vllm/models/deepseek_v41/common/vl_cudagraph.py`, `vllm/models/deepseek_v4/common/vision.py` |
| 2026-09-26 | [#58586](https://github.com/vllm-project/vllm/pull/58586) | merged | [Kernel][DSV4.1] Fuse MoE finalize into the TP all-reduce + mHC boundary | `vllm/models/deepseek_v41/nvidia/ops/cute_dsl/all_reduce_mhc.py`, `vllm/models/deepseek_v41/nvidia/ops/cute_dsl/primitives.py`, `vllm/models/deepseek_v41/nvidia/ops/mhc.py` |
| 2026-09-26 | [#58678](https://github.com/vllm-project/vllm/pull/58678) | merged | [Perf][DSv4.1] Shard the Engram wkv projection across TP ranks | `vllm/models/deepseek_v41/common/engram.py`, `tests/kernels/test_engram.py` |
| 2026-09-27 | [#57407](https://github.com/vllm-project/vllm/pull/57407) | merged | [ROCm][Perf] Enable layer-aware CSA2 multi-stream overlap for DeepSeek-V4.1-Flash | `vllm/models/deepseek_v41/amd/rocm.py`, `vllm/models/deepseek_v41/attention.py` |
| 2026-09-27 | [#58634](https://github.com/vllm-project/vllm/pull/58634) | merged | [Perf][DSv4.1] Fuse small-batch WO-A with inverse RoPE and MXFP8 quant on SM100/SM103 | `vllm/models/deepseek_v41/nvidia/ops/fused_wo_a.py`, `vllm/models/deepseek_v41/nvidia/ops/o_proj.py`, `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` |
| 2026-09-28 | [#58983](https://github.com/vllm-project/vllm/pull/58983) | merged | [ROCm][Refactor] Move DeepSeek-V4/V4.1 multi-stream overlap gate to ROCm platform | `vllm/models/deepseek_v4/amd/rocm.py`, `vllm/models/deepseek_v41/amd/rocm.py`, `vllm/platforms/rocm.py` |
| 2026-09-29 | [#57898](https://github.com/vllm-project/vllm/pull/57898) | merged | [Bugfix] Profile maximum DeepSeek V4.1 vision features | `vllm/models/deepseek_v41/common/mm_preprocess.py` |
| 2026-09-29 | [#58132](https://github.com/vllm-project/vllm/pull/58132) | merged | [Model] Decoder-side SWA bounded replay for DeepSeek-V4.1 | `vllm/models/deepseek_v41/nvidia/model_state.py`, `vllm/models/deepseek_v41/nvidia/model.py`, `tests/models/test_deepseek_v41_replay_batch.py` |
| 2026-09-29 | [#58655](https://github.com/vllm-project/vllm/pull/58655) | merged | [ROCm][DSv4.1][Perf] Run the delayed mHC seams through aiter's fused Triton kernel | `vllm/models/deepseek_v41/amd/model.py` |
| 2026-09-29 | [#58671](https://github.com/vllm-project/vllm/pull/58671) | merged | [ROCm][DSv4.1] Paged MXFP4 sparse indexer on aiter's MQA-logits kernel | `vllm/models/deepseek_v41/amd/rocm.py`, `vllm/models/deepseek_v41/attention.py`, `vllm/config/attention.py` |
| 2026-09-29 | [#59119](https://github.com/vllm-project/vllm/pull/59119) | merged | [DSv4.1] Avoid runtime recompiles of _ring_slot_mapping_kernel | `vllm/models/deepseek_v41/compressor.py` |
| 2026-09-30 | [#58539](https://github.com/vllm-project/vllm/pull/58539) | merged | [ROCm][DSv4.1][Perf] Use the shared prefill chunk plan in the ROCm sparse prefill | `vllm/models/deepseek_v41/amd/rocm.py` |
| 2026-10-01 | [#59327](https://github.com/vllm-project/vllm/pull/59327) | merged | [Perf][DSv4.1] Faster Engram host lookups: sorted rows, inline big lookups | `vllm/models/deepseek_v41/common/engram.py`, `vllm/models/deepseek_v41/nvidia/engram.py`, `vllm/models/deepseek_v41/nvidia/model.py` |
| 2026-10-05 | [#58560](https://github.com/vllm-project/vllm/pull/58560) | merged | [Bugfix][DSv4.1] Keep the compressor ring out of the null block | `vllm/models/deepseek_v41/compressor.py` |
| 2026-10-06 | [#56720](https://github.com/vllm-project/vllm/pull/56720) | merged | [ROCm][DSv4.1][Perf] One-pass dequantize and a gather-sized grid for the compressed K cache | `vllm/models/deepseek_v41/common/ops/cache_utils.py`, `vllm/models/deepseek_v41/amd/rocm.py` |
| 2026-10-06 | [#59532](https://github.com/vllm-project/vllm/pull/59532) | merged | [Perf][DSv4.1] Run decoder replay layers in CUDA graphs and trim in PIECEWISE graphs | `vllm/models/deepseek_v41/nvidia/model_state.py`, `vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py`, `vllm/models/deepseek_v41/decoder_replay_layers.py` |
| 2026-10-06 | [#60064](https://github.com/vllm-project/vllm/pull/60064) | merged | [Model][DeepSeek-V4.1] Permute mega-attention wq_b / wo_a while loading | `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py`, `vllm/models/deepseek_v41/common/ops/fused_layout.py`, `vllm/models/deepseek_v41/nvidia/dspark.py` |
| 2026-10-07 | [#60378](https://github.com/vllm-project/vllm/pull/60378) | merged | [CI][ROCm] Skip DSv4.1 decoder replay graph test on ROCm | `tests/models/test_deepseek_v41_decoder_replay_layers.py` |
| 2026-10-07 | [#60392](https://github.com/vllm-project/vllm/pull/60392) | merged | [CI][ROCm] Re-enable the DSv4.1 decoder replay graph test on ROCm | `tests/models/test_deepseek_v41_decoder_replay_layers.py` |
| 2026-10-08 | [#59655](https://github.com/vllm-project/vllm/pull/59655) | merged | [Bugfix] [Spec Decode] DeepSeek V4/V4.1 NVFP4: keep ignored MTP/DSpark experts on MXFP4 | `vllm/models/deepseek_v41/quant_config.py`, `tests/evals/gsm8k/configs/DeepSeek-V4.1-Flash-NVFP4-DSpark-TP4.yaml` |
| 2026-10-08 | [#56638](https://github.com/vllm-project/vllm/pull/56638) | merged | [ROCm][DSv4.1][Perf] Replace the Torch prefill combine with the shared combine_topk_swa_indices kernel | `vllm/models/deepseek_v41/amd/rocm.py`, `vllm/models/deepseek_v41/common/ops/cache_utils.py`, `tests/v1/attention/test_deepseek_v4_swa_visible.py` |
| 2026-10-09 | [#59894](https://github.com/vllm-project/vllm/pull/59894) | merged | [Perf][DSv4.1] Trim the last KV-source layer in decoder replay | `vllm/models/deepseek_v41/nvidia/model_state.py`, `vllm/models/deepseek_v41/nvidia/model.py`, `vllm/models/deepseek_v41/decoder_replay_layers.py` |
| 2026-10-09 | [#59923](https://github.com/vllm-project/vllm/pull/59923) | merged | [Perf][DSv4.1] Exchange packed FP8 Engram rows across DP and feed wkv MXFP8 | `vllm/models/deepseek_v41/common/engram.py`, `vllm/models/deepseek_v41/nvidia/ops/engram_peer.py`, `vllm/models/deepseek_v41/nvidia/model.py` |
| 2026-10-10 | [#60397](https://github.com/vllm-project/vllm/pull/60397) | merged | [ROCm][Perf][DSv4.1] Mono decode layer for DeepSeek-V4.1-Flash on MI355X | `vllm/models/deepseek_v41/amd/mono/stages/moe.py`, `vllm/models/deepseek_v41/amd/mono/layer.py`, `vllm/models/deepseek_v41/amd/mono/attention/back.py` |
| 2026-10-12 | [#61041](https://github.com/vllm-project/vllm/pull/61041) | merged | [Bugfix][DSv4.1] Match decoder-replay input_ids dtype for FlashInfer MegaMoE | `tests/models/test_deepseek_v41_decoder_replay_layers.py`, `vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py` |
| 2026-10-13 | [#61082](https://github.com/vllm-project/vllm/pull/61082) | merged | [ROCm][Perf][DSv4.1] Mono decode on every backbone layer | `vllm/models/deepseek_v41/amd/mono_decode.py`, `vllm/models/deepseek_v41/amd/mono/layer.py`, `tests/models/test_dsv41_mono_decode.py` |
| 2026-10-13 | [#59039](https://github.com/vllm-project/vllm/pull/59039) | merged | [ROCm][Perf][DSv4.1] Enable decoder SWA bounded replay | `tests/models/test_deepseek_v41_amd_replay_forward.py`, `vllm/models/deepseek_v41/amd/model.py`, `tests/models/test_deepseek_v41_replay_batch.py` |
| 2026-10-14 | [#61697](https://github.com/vllm-project/vllm/pull/61697) | merged | [ROCm] Bump AITER to v0.1.25 and relax the DSv4.1 mono MoE tolerance | `tests/models/test_dsv41_mono_numerics.py` |
| 2026-10-15 | [#58151](https://github.com/vllm-project/vllm/pull/58151) | merged | [ROCm][DSv4.1] Enable DSpark adaptive verification | `vllm/models/deepseek_v41/amd/rocm.py`, `tests/v1/attention/test_deepseek_v4_rocm_adaptive.py` |
| 2026-10-15 | [#61763](https://github.com/vllm-project/vllm/pull/61763) | merged | [CI] Pin DeepSeek-V4.1-Flash-NVFP4 eval to its FP8-Engram revision | `tests/evals/gsm8k/configs/DeepSeek-V4.1-Flash-NVFP4-DSpark-TP4.yaml` |
| 2026-10-15 | [#58689](https://github.com/vllm-project/vllm/pull/58689) | merged | [ROCm][DSv4.1] Disambiguate ROCm attention class names | `vllm/models/deepseek_v41/amd/rocm.py`, `vllm/models/deepseek_v41/amd/model.py`, `vllm/models/deepseek_v41/amd/mono_decode.py` |
| 2026-10-15 | [#61643](https://github.com/vllm-project/vllm/pull/61643) | merged | [Bugfix][MoE] Keep routing rows during DeepSeek V4.1 decoder replay | `tests/models/test_deepseek_v41_replay_batch.py`, `vllm/models/deepseek_v41/nvidia/model_state.py` |
| 2026-10-15 | [#61371](https://github.com/vllm-project/vllm/pull/61371) | merged | [Kernel][DSv4.1] Bump FlashMLA to the 2026.09.30 release and its interleaved V4.1 KV cache | `vllm/models/deepseek_v41/attention.py`, `vllm/models/deepseek_v41/common/ops/cache_utils.py`, `vllm/models/deepseek_v4/nvidia/ops/dequant_gather_k_cutedsl.py` |
| 2026-10-16 | [#58872](https://github.com/vllm-project/vllm/pull/58872) | merged | [Perf][DSv4.1] Split fused_wqa_wkv by token across TP ranks on SM90 | `vllm/models/deepseek_v41/nvidia/model.py`, `vllm/models/deepseek_v41/attention.py` |
| 2026-10-16 | [#59857](https://github.com/vllm-project/vllm/pull/59857) | merged | [Feature][PCP] Add DeepSeek-V4.1-Flash support | `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py`, `vllm/models/deepseek_v41/compressor.py`, `tests/models/test_deepseek_v41_pcp.py` |
| 2026-10-17 | [#61960](https://github.com/vllm-project/vllm/pull/61960) | merged | [CI][ROCm][Bugfix] DeepSeek V4.1: don't pass expert intermediate padding to AITER | `vllm/models/deepseek_v4/amd/model.py`, `vllm/models/deepseek_v41/amd/model.py` |
| 2026-10-17 | [#58857](https://github.com/vllm-project/vllm/pull/58857) | merged | [Model] DeepSeek-V4/V4.1 VL: stream language-model weights instead of sorting the checkpoint | `vllm/models/deepseek_v4/common/vl_model.py`, `vllm/models/deepseek_v41/nvidia/vl_model.py` |
| 2026-10-17 | [#62179](https://github.com/vllm-project/vllm/pull/62179) | merged | [Doc] Sync DeepSeek-V4.1-Flash recipe with vllm-project/recipes#1136, #1137 | `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` |
| 2026-10-19 | [#62131](https://github.com/vllm-project/vllm/pull/62131) | merged | [ROCm][Perf][DSv4.1] Mono decode for the DSpark draft layers | `vllm/models/deepseek_v41/amd/mono_decode.py`, `vllm/models/deepseek_v41/amd/mono/layer.py`, `vllm/models/deepseek_v41/amd/mono/runner.py` |
| 2026-10-19 | [#62269](https://github.com/vllm-project/vllm/pull/62269) | merged | [Bugfix][DSv4.1] Keep the Engram all-to-all buffers in one allocator | `vllm/models/deepseek_v41/common/engram.py` |
| 2026-10-19 | [#60792](https://github.com/vllm-project/vllm/pull/60792) | merged | [Bugfix][Frontend] Align DeepSeek V4.1 images with rendered content | `tests/tokenizers_/test_deepseek_v41.py`, `vllm/tokenizers/deepseek_v41_encoding.py`, `vllm/tokenizers/deepseek_v41.py` |
| 2026-10-19 | [#62183](https://github.com/vllm-project/vllm/pull/62183) | merged | [Feature][PCP] Support APC and encoder-side SWA bounded replay for DeepSeek-V4.1-Flash | `vllm/models/deepseek_v41/nvidia/model_state.py`, `vllm/models/deepseek_v41/nvidia/model.py`, `vllm/models/deepseek_v41/attention.py` |
| 2026-10-19 | [#60118](https://github.com/vllm-project/vllm/pull/60118) | merged | [Perf][DSv4.1] MegaAttn: wo_a writes wo_b's MXFP8 input | `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py`, `tests/kernels/test_dsv41_mega_attn_layouts.py` |
| 2026-10-19 | [#62200](https://github.com/vllm-project/vllm/pull/62200) | merged | [Bugfix][Rust Frontend] Match DeepSeek-V4.1 renderer to the 1017 reference encoding | `rust/src/chat/src/renderer/deepseek_v41/tests.rs` |
| 2026-10-19 | [#62199](https://github.com/vllm-project/vllm/pull/62199) | merged | [Bugfix][Frontend] Match DeepSeek-V4.1 encoder to the 1017 reference encoding | `tests/tokenizers_/fixtures/deepseek_v41/test_input_3.json`, `tests/tokenizers_/fixtures/deepseek_v41/test_input_1.json`, `tests/tokenizers_/test_deepseek_v41.py` |
| 2026-10-19 | [#62208](https://github.com/vllm-project/vllm/pull/62208) | merged | [Bugfix][DeepSeek V4.1] Inject Engram at pipeline stage entry | `tests/models/test_deepseek_v41_pipeline.py`, `vllm/models/deepseek_v41/nvidia/model.py` |
| 2026-10-19 | [#62534](https://github.com/vllm-project/vllm/pull/62534) | merged | [Doc] Document DeepSeek-V4.1-Flash Dynamo sidecar serving / 记录 DeepSeek-V4.1-Flash Dynamo sidecar 部署 | `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` |
| 2026-10-20 | [#62561](https://github.com/vllm-project/vllm/pull/62561) | merged | [Doc] Document DeepSeek-V4.1-Flash B300 and GB300 Dynamo disaggregated profiles | `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` |
| 2026-10-20 | [#60731](https://github.com/vllm-project/vllm/pull/60731) | merged | [ROCm][Perf][DSv4.1] Mono decode on MI300X and MI325X (gfx942) | `vllm/models/deepseek_v41/amd/ops/topk512_gfx942.cu`, `tests/kernels/models/amd/test_dsv41_mono_gfx942.py`, `vllm/models/deepseek_v41/amd/mono/stages/moe.py` |
| 2026-10-20 | [#62421](https://github.com/vllm-project/vllm/pull/62421) | merged | [ROCm][Model] DeepSeek-V4.1 VL: stream language-model weights on ROCm | `vllm/models/deepseek_v41/amd/vl_model.py` |
| 2026-10-20 | [#62670](https://github.com/vllm-project/vllm/pull/62670) | merged | [Doc] Document DeepSeek-V4.1-Flash B300 aggregate AgentX config | `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` |
| 2026-10-20 | [#62541](https://github.com/vllm-project/vllm/pull/62541) | merged | [Doc] Document the DeepSeek-V4.1-Flash B200 AgentX profile in the guide and command builder | `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` |
| 2026-10-21 | [#62652](https://github.com/vllm-project/vllm/pull/62652) | merged | [Bugfix][Model] Preserve target-token scoring rows during DeepSeek-V4.1 replay | `tests/models/test_deepseek_v41_replay_batch.py`, `vllm/models/deepseek_v41/nvidia/model_state.py` |
| 2026-10-21 | [#62954](https://github.com/vllm-project/vllm/pull/62954) | merged | [Doc] DeepSeek-V4.1-Flash: document B200 AgentX router and drop removed c64 points | `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` |
| 2026-10-21 | [#61868](https://github.com/vllm-project/vllm/pull/61868) | merged | [Perf][DSv4.1] DeepSeek-V4.1-Flash specialized decode on GB300 | `vllm/models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_gemm_cute.py`, `tests/models/deepseek_v41/nvidia/specialized_decode/test_kernels.py`, `tests/models/deepseek_v41/nvidia/specialized_decode/test_numerics.py` |
| 2026-10-22 | [#62971](https://github.com/vllm-project/vllm/pull/62971) | merged | [Doc] DeepSeek-V4.1-Flash: fix TP4 c32 max-num-seqs in the B200 AgentX guide | `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` |
| 2026-10-22 | [#61615](https://github.com/vllm-project/vllm/pull/61615) | merged | [Perf] Enable small-head FlashMLA sparse prefill for DS V4.1 on SM90 | `vllm/models/deepseek_v41/nvidia/flashmla.py` |
| 2026-10-22 | [#63009](https://github.com/vllm-project/vllm/pull/63009) | merged | [ROCm][DSv4.1] Allocate offloaded Engram tables at their exact size | `vllm/models/deepseek_v41/common/engram.py`, `tests/kernels/test_engram.py`, `vllm/config/engram.py` |
| 2026-10-22 | [#63007](https://github.com/vllm-project/vllm/pull/63007) | merged | [Bugfix][ROCm][DSv4.1] Gather Engram hashes across DP replicas in the AMD model | `vllm/models/deepseek_v41/amd/model.py` |
| 2026-10-23 | [#60613](https://github.com/vllm-project/vllm/pull/60613) | merged | [Bugfix][DSv4.1] Seed the -1 sentinel in the prefill sparse index workspace | `vllm/models/deepseek_v41/common/ops/cache_utils.py` |
| 2026-10-23 | [#63344](https://github.com/vllm-project/vllm/pull/63344) | merged | [Doc][ROCm] Document DeepSeek-V4.1-Flash MI355X AgentX TP2 profiles | `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` |
| 2026-10-23 | [#62384](https://github.com/vllm-project/vllm/pull/62384) | merged | [Feature][PCP] Support decoder-side SWA bounded replay with APC for DeepSeek-V4.1-Flash | `vllm/models/deepseek_v41/nvidia/model_state.py`, `tests/models/test_deepseek_v41_pcp.py`, `tests/models/test_deepseek_v41_replay_batch.py` |
| 2026-10-24 | [#62713](https://github.com/vllm-project/vllm/pull/62713) | merged | [DeepSeek][ROCm] V4.1-Flash: enable --monokernel on MI325X | `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` |
| 2026-10-26 | [#63560](https://github.com/vllm-project/vllm/pull/63560) | merged | [Recipe] DeepSeek-V4.1-Flash: AgentX lanes as tuned presets | `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` |
| 2026-10-26 | [#62091](https://github.com/vllm-project/vllm/pull/62091) | merged | [Perf][DSv4.1] Read GPU Engram tables from peers' HBM instead of DP collectives | `vllm/models/deepseek_v41/common/engram.py`, `vllm/models/deepseek_v41/nvidia/model.py`, `tests/kernels/test_engram.py` |
| 2026-10-26 | [#63665](https://github.com/vllm-project/vllm/pull/63665) | merged | [Doc][ROCm] Update DeepSeek-V4.1-Flash MI355X AgentX scheduling profiles | `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` |
| 2026-10-26 | [#63576](https://github.com/vllm-project/vllm/pull/63576) | merged | [Bugfix][ROCm][DSv4.1] Await krdy before K2's combine reads klen in index-source launches | `vllm/models/deepseek_v41/amd/mono/attention/back.py` |
| 2026-10-26 | [#61994](https://github.com/vllm-project/vllm/pull/61994) | merged | [Spec Decode] Support PCP with DSpark for DeepSeek-V4.1 | `vllm/models/deepseek_v41/compressor.py`, `tests/models/test_deepseek_v41_pcp.py`, `vllm/models/deepseek_v41/nvidia/model.py` |
| 2026-10-27 | [#59986](https://github.com/vllm-project/vllm/pull/59986) | merged | [Bugfix][Attention] Keep DSV4.1 sparse prefill out of FULL cudagraphs | `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py`, `vllm/models/deepseek_v41/nvidia/flashmla.py`, `vllm/models/deepseek_v41/sparse_mla.py` |
| 2026-10-27 | [#63063](https://github.com/vllm-project/vllm/pull/63063) | merged | [Perf][DSpark] Stack DeepSeek V41 context WKV projections | `vllm/models/deepseek_v41/nvidia/dspark.py` |
| 2026-10-27 | [#62011](https://github.com/vllm-project/vllm/pull/62011) | merged | [Perf] Enable DeepGEMM sparse MQA logits on the FP8 indexer cache, DSv4.1 | `vllm/models/deepseek_v41/attention.py`, `vllm/config/attention.py` |
| 2026-10-27 | [#63155](https://github.com/vllm-project/vllm/pull/63155) | merged | [Perf][DSv4.1] Capture the decoder replay graphs on the model graphs' stream | `vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py`, `tests/models/test_deepseek_v41_decoder_replay_layers.py`, `vllm/models/deepseek_v41/decoder_replay_layers.py` |
| 2026-10-28 | [#63018](https://github.com/vllm-project/vllm/pull/63018) | merged | [Perf][DSv4.1] Tile the NVFP4 compressed-KV dequant-gather | `vllm/models/deepseek_v41/common/ops/cache_utils.py` |
| 2026-10-28 | [#63914](https://github.com/vllm-project/vllm/pull/63914) | merged | [Bugfix][DSv4.1] Keep the specialized decode's FlashInfer paths on newer FlashInfer | `vllm/models/deepseek_v41/nvidia/specialized_decode/attention/sparse_mla.py`, `vllm/models/deepseek_v41/nvidia/specialized_decode/AGENTS.md`, `tests/models/deepseek_v41/nvidia/specialized_decode/test_numerics.py` |
| 2026-10-29 | [#63047](https://github.com/vllm-project/vllm/pull/63047) | merged | [Bugfix][DSv4.1] Budget prefill memory the startup profile misses | `vllm/models/deepseek_v41/amd/model.py`, `vllm/models/deepseek_v41/nvidia/model.py`, `tests/v1/attention/test_indexer_deepseek_v4_slot_mapping.py` |
| 2026-10-29 | [#64532](https://github.com/vllm-project/vllm/pull/64532) | merged | [ROCm][DSv4.1] Lift the skinny-GEMM cap in the gfx942 draft lm_head test | `tests/kernels/models/amd/test_dsv41_gfx942_draft_lm_head.py` |
| 2026-10-29 | [#59131](https://github.com/vllm-project/vllm/pull/59131) | merged | [Perf][DSv4.1] Gather the compressed KV once per KV-source group in prefill | `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` |
| 2026-10-29 | [#62359](https://github.com/vllm-project/vllm/pull/62359) | merged | [Perf][DSv4.1] Share Engram host tables as host-NUMA cuMem across DP ranks | `vllm/models/deepseek_v41/common/engram.py`, `vllm/config/engram.py` |
| 2026-10-29 | [#63816](https://github.com/vllm-project/vllm/pull/63816) | merged | [Bugfix][ROCm][DSv4.1] Guard NaN scores in gfx942 mono routing | `tests/kernels/models/amd/test_dsv41_mono_gfx942.py`, `vllm/models/deepseek_v41/amd/mono/stages/moe.py` |
| 2026-10-29 | [#64101](https://github.com/vllm-project/vllm/pull/64101) | merged | [ROCm][Perf][DSv4.1] Mono decode at TP8 on MI355X | `vllm/models/deepseek_v41/amd/mono/attention/back.py`, `vllm/models/deepseek_v41/amd/mono/stages/gemv.py`, `vllm/models/deepseek_v41/amd/mono/attention/plan.py` |
| 2026-10-30 | [#63885](https://github.com/vllm-project/vllm/pull/63885) | merged | [ROCm][Perf][DSv4.1] Build the SWA decode metadata in one launch | `tests/models/test_dsv41_mono_decode.py`, `vllm/models/deepseek_v41/amd/ops/__init__.py`, `vllm/models/deepseek_v41/amd/ops/swa_decode_meta.py` |
| 2026-10-30 | [#61971](https://github.com/vllm-project/vllm/pull/61971) | merged | [Perf][DSv4.1] Bump FlashMLA to pass int64 positions to MegaAttn | `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py`, `benchmarks/kernels/benchmark_dsv41_mega_attn.py` |
| 2026-10-31 | [#64094](https://github.com/vllm-project/vllm/pull/64094) | merged | [ROCm][DSv4.1][Perf] Enable prefix-cache SWA replay on gfx950 | `vllm/models/deepseek_v41/attention.py`, `vllm/models/deepseek_v41/amd/model.py`, `tests/v1/attention/test_deepseek_v4_swa_visible.py` |
| 2026-10-31 | [#63098](https://github.com/vllm-project/vllm/pull/63098) | merged | [Feature][DSv4.1] Enable PCP with PP or DP | `tests/models/test_deepseek_v41_pcp.py`, `vllm/models/deepseek_v41/nvidia/model.py` |
| 2026-10-31 | [#64804](https://github.com/vllm-project/vllm/pull/64804) | merged | [Docs][ROCm] Add DeepSeek-V4.1-Flash MI355X TP8 concurrency-1 AgentX preset | `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` |
| 2026-11-02 | [#60543](https://github.com/vllm-project/vllm/pull/60543) | merged | [Bugfix][DSv4.1] Autotune the sparse indexer's wq_b GEMM | `vllm/models/deepseek_v41/attention.py` |
| 2026-11-02 | [#64816](https://github.com/vllm-project/vllm/pull/64816) | merged | [Perf][DSv4.1] Vectorize first-layer HC expansion copy | `vllm/models/deepseek_v41/nvidia/ops/mhc.py`, `vllm/models/deepseek_v41/nvidia/model.py` |
| 2026-11-02 | [#64971](https://github.com/vllm-project/vllm/pull/64971) | merged | [Bugfix][Frontend] Fix tool_reference results on DeepSeek V4.1 and /v1/messages | `tests/tokenizers_/test_deepseek_v41.py`, `vllm/tokenizers/deepseek_v41.py` |
| 2026-11-02 | [#63892](https://github.com/vllm-project/vllm/pull/63892) | merged | [ROCm][Perf][DSv4.1] Mono: batch TP4 K2's X8 copies, load its push's peer bases late | `tests/models/test_dsv41_mono_numerics.py`, `vllm/models/deepseek_v41/amd/mono/stages/moe.py`, `vllm/models/deepseek_v41/amd/mono/layer.py` |
| 2026-11-02 | [#64589](https://github.com/vllm-project/vllm/pull/64589) | merged | [Docs] Add DeepSeek-V4.1-Flash MI325X AgentX preset | `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` |
| 2026-11-02 | [#64815](https://github.com/vllm-project/vllm/pull/64815) | merged | [Perf][MXFP8] Keep DeepSeek-V4.1 fusions on the torch._scaled_mm kernel | `vllm/models/deepseek_v41/common/ops/query_quant.py`, `vllm/models/deepseek_v41/nvidia/ops/o_proj.py` |
| 2026-11-02 | [#62632](https://github.com/vllm-project/vllm/pull/62632) | merged | [Perf][Kernel][DSv4.1] Copy-based Q zero-pad for large eager mega-attention steps | `vllm/models/deepseek_v41/attention.py`, `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py`, `tests/kernels/test_fused_deepseek_v4_qnorm_rope_kv_insert.py` |
| 2026-11-03 | [#64442](https://github.com/vllm-project/vllm/pull/64442) | merged | [Perf][DSpark][DSv4.1] Fuse the Markov sampling loop on NVIDIA by inverse CDF | `vllm/models/deepseek_v41/nvidia/ops/fused_markov.py`, `tests/models/deepseek_v41/nvidia/test_fused_markov.py`, `vllm/models/deepseek_v41/nvidia/dspark.py` |
| 2026-11-03 | [#62802](https://github.com/vllm-project/vllm/pull/62802) | merged | [EPD] Support DeepSeek-V4.1 image metadata-only inputs | `tests/models/multimodal/processing/test_deepseek_v4_vl.py`, `vllm/models/deepseek_v41/common/mm_preprocess.py`, `vllm/models/deepseek_v41/amd/vl_model.py` |
| 2026-11-03 | [#64974](https://github.com/vllm-project/vllm/pull/64974) | merged | [Refactor][DSv4.1] Remove duplicated code | `vllm/models/deepseek_v41/common/ops/cache_utils.py`, `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py`, `vllm/models/deepseek_v41/nvidia/model.py` |
| 2026-11-03 | [#57245](https://github.com/vllm-project/vllm/pull/57245) | merged | [LoRA] Add DeepSeek V4.1 language-model adapter support | `vllm/models/deepseek_v41/nvidia/model.py`, `vllm/models/deepseek_v41/nvidia/vl_model.py`, `vllm/models/deepseek_v41/attention.py` |
| 2026-11-03 | [#65030](https://github.com/vllm-project/vllm/pull/65030) | merged | [Perf][Model] DeepSeek V4/V4.1 Vision: encode a call's images in packed passes | `vllm/models/deepseek_v4/common/vision.py`, `vllm/models/deepseek_v4/common/vl_model.py`, `vllm/models/deepseek_v41/amd/vl_model.py` |
| 2026-11-03 | [#62633](https://github.com/vllm-project/vllm/pull/62633) | merged | [Perf][Kernel][DSv4.1] Swap-AB CuTe DSL decode attention for small TP2/TP4 steps | `vllm/models/deepseek_v41/nvidia/ops/swapab_decode_attn.py`, `tests/models/deepseek_v41/nvidia/test_swapab_decode.py`, `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` |
| 2026-11-04 | [#62647](https://github.com/vllm-project/vllm/pull/62647) | merged | [Bugfix][Frontend] Materialize DeepSeek V4.1 content iterators before deepcopy | `tests/tokenizers_/test_deepseek_v41.py`, `vllm/tokenizers/deepseek_v41.py` |
| 2026-11-04 | [#62729](https://github.com/vllm-project/vllm/pull/62729) | merged | [Bugfix] Honor add_generation_prompt and continue_final_message in the DeepSeek V4.1 tokenizer | `tests/tokenizers_/test_deepseek_v41.py`, `vllm/tokenizers/deepseek_v41_encoding.py`, `vllm/tokenizers/deepseek_v41.py` |
| 2026-11-04 | [#63921](https://github.com/vllm-project/vllm/pull/63921) | merged | [Perf][DSv4.1] Extend the latency_specialized decode on NVIDIA | `vllm/models/deepseek_v41/nvidia/specialized_decode/attention/decode_topk_cute.py`, `vllm/models/deepseek_v41/nvidia/specialized_decode/attention/sparse_mla_cute.py`, `vllm/models/deepseek_v41/nvidia/ops/cute_dsl/all_reduce_mhc.py` |
| 2026-11-04 | [#59802](https://github.com/vllm-project/vllm/pull/59802) | merged | [ROCm][DSv4.1][Perf] Overlap the mHC gate projection with attention and FFN | `vllm/models/deepseek_v41/amd/mhc.py`, `vllm/models/deepseek_v41/amd/model.py` |
| 2026-11-04 | [#63367](https://github.com/vllm-project/vllm/pull/63367) | merged | [ROCm][DSv4.1] Shard the Engram gate so TP ranks gather only the value slice | `vllm/models/deepseek_v41/amd/engram.py`, `vllm/models/deepseek_v41/common/engram.py`, `vllm/models/deepseek_v41/amd/model.py` |
| 2026-11-05 | [#65552](https://github.com/vllm-project/vllm/pull/65552) | merged | [CI][DSv4.1] Give the MXFP8 linear test stub a params_dtype | `tests/models/deepseek_v41/nvidia/specialized_decode/test_kernels.py` |
| 2026-11-05 | [#60762](https://github.com/vllm-project/vllm/pull/60762) | merged | [Bugfix][DSv4.1] Declare 64-token kernel blocks for SM120 sparse backends | `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` |
| 2026-11-05 | [#63027](https://github.com/vllm-project/vllm/pull/63027) | merged | [ROCm][Perf][DSv4.1] Mono: tuned K1/K2 for the TP2 compress-ratio-2 layers on MI355X | `vllm/models/deepseek_v41/amd/mono/stages/moe.py`, `vllm/models/deepseek_v41/amd/mono/stages/seam.py`, `vllm/models/deepseek_v41/amd/mono/layer.py` |
| 2026-11-05 | [#63891](https://github.com/vllm-project/vllm/pull/63891) | merged | [ROCm][Perf][DSv4.1] Run DSpark's fused Markov sampling on gfx950 with --monokernel | `tests/models/test_dsv41_mono_decode.py`, `vllm/models/deepseek_v41/amd/ops/fused_markov.py`, `vllm/models/deepseek_v41/amd/ops/__init__.py` |
| 2026-11-05 | [#65986](https://github.com/vllm-project/vllm/pull/65986) | merged | [Recipes] Update DeepSeek-V4.1-Flash AgentX presets for GB200 and B200 | `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` |
| 2026-11-06 | [#65249](https://github.com/vllm-project/vllm/pull/65249) | merged | [ROCm][DSv4.1] Enable prefix-cache SWA replay on gfx942 | `vllm/models/deepseek_v41/attention.py`, `vllm/models/deepseek_v41/amd/model.py`, `tests/v1/attention/test_deepseek_v4_swa_visible.py` |
| 2026-11-06 | [#62517](https://github.com/vllm-project/vllm/pull/62517) | merged | [Bugfix][Parser] DeepSeek V4.1: don't leak a ` ` opener into content | `tests/parser/engine/test_deepseek_v41.py`, `vllm/parser/deepseek_v41.py` |
| 2026-11-09 | [#65524](https://github.com/vllm-project/vllm/pull/65524) | merged | [Perf][DSv4.1] Replay one row for far prefill chunks | `vllm/models/deepseek_v41/nvidia/model_state.py`, `tests/models/test_deepseek_v41_replay_batch.py`, `vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py` |
| 2026-11-09 | [#66397](https://github.com/vllm-project/vllm/pull/66397) | merged | [ROCm][Bugfix] Build DSv4.1 replay builders at warmup and the DSv4/DSv4.1 mono runner at load | `tests/models/test_dsv4_mono_decode.py`, `vllm/models/deepseek_v41/nvidia/model_state.py`, `vllm/models/deepseek_v4/amd/mono_decode.py` |
| 2026-11-10 | [#64715](https://github.com/vllm-project/vllm/pull/64715) | merged | [ROCm][UMBP] Support UMBP standalone mode for DeepSeek-V4.1-Flash | `vllm/models/deepseek_v41/amd/rocm.py`, `vllm/models/deepseek_v41/attention.py` |
| 2026-11-10 | [#66500](https://github.com/vllm-project/vllm/pull/66500) | merged | [ROCm][DSv4.1] Look up only local Engram hashes for peer-read tables | `vllm/models/deepseek_v41/amd/model.py` |
| 2026-11-10 | [#64001](https://github.com/vllm-project/vllm/pull/64001) | merged | [ROCm][DSv4.1] Avoid runtime JIT for offset combine_topk_swa_indices inputs | `vllm/models/deepseek_v41/common/ops/cache_utils.py`, `tests/kernels/attention/test_deepseek_v41_combine_topk_swa_warmup.py` |
| 2026-11-10 | [#66644](https://github.com/vllm-project/vllm/pull/66644) | merged | [ROCm][DSv4.1] Wire AITER MegaMoE into the V4.1 model | `vllm/models/deepseek_v41/amd/model.py`, `vllm/models/deepseek_v41/amd/dspark.py`, `tests/models/test_deepseek_v41_amd_replay_forward.py` |
| 2026-11-10 | [#63893](https://github.com/vllm-project/vllm/pull/63893) | merged | [ROCm][Perf][DSv4.1] Mono: tuned K1 at TP4 | `vllm/models/deepseek_v41/amd/mono/layer.py`, `vllm/models/deepseek_v41/amd/mono/runner.py`, `tests/models/test_dsv41_mono_numerics.py` |
| 2026-11-10 | [#64153](https://github.com/vllm-project/vllm/pull/64153) | merged | [ROCm][Perf][DSv4.1] Mono: batch TP8 K2's X8 copies, load its push's peer bases late | `vllm/models/deepseek_v41/amd/mono/stages/moe.py`, `vllm/models/deepseek_v41/amd/mono/layer.py` |
| 2026-11-10 | [#66652](https://github.com/vllm-project/vllm/pull/66652) | merged | [Perf][DSv4.1] CuTe DSL mHC boundary for decode batches up to 336 tokens | `vllm/models/deepseek_v41/nvidia/ops/mhc_boundary.py`, `vllm/models/deepseek_v41/nvidia/ops/mhc.py`, `vllm/models/deepseek_v41/nvidia/model.py` |
| 2026-11-11 | [#64152](https://github.com/vllm-project/vllm/pull/64152) | merged | [ROCm][Perf][DSv4.1] Mono: tuned K1 at TP8 | `vllm/models/deepseek_v41/amd/mono/README.md`, `vllm/models/deepseek_v41/amd/mono/layer.py` |
| 2026-11-11 | [#66848](https://github.com/vllm-project/vllm/pull/66848) | merged | [Bugfix][Tokenizers] Raise ValueError on unknown message role in deepseek_v41_encoding | `tests/tokenizers_/test_deepseek_v41.py`, `vllm/tokenizers/deepseek_v41_encoding.py` |
| 2026-11-11 | [#61530](https://github.com/vllm-project/vllm/pull/61530) | merged | [Model][DSV4.1] Support MXFP4-packed Engram embedding tables | `vllm/models/deepseek_v41/common/engram.py`, `tests/evals/gsm8k/configs/DeepSeek-V4.1-Flash-NVFP4-DSpark-TP4.yaml`, `tests/kernels/test_engram.py` |
| 2026-11-11 | [#66552](https://github.com/vllm-project/vllm/pull/66552) | merged | [Perf][DSv4.1] Engram: 128-row lookup tiles; split GPU tables across engines | `vllm/models/deepseek_v41/common/engram.py`, `vllm/models/deepseek_v41/nvidia/ops/engram_fabric_table.py`, `vllm/config/engram.py` |
| 2026-11-11 | [#61869](https://github.com/vllm-project/vllm/pull/61869) | merged | [Perf][DSv4.1] DSpark draft on the specialized decode | `vllm/models/deepseek_v41/nvidia/specialized_decode/sampling/sharded_markov_cute.py`, `vllm/models/deepseek_v41/nvidia/specialized_decode/sampling/sharded_markov.py`, `vllm/models/deepseek_v41/nvidia/specialized_decode/runtime/draft.py` |
| 2026-11-12 | [#64883](https://github.com/vllm-project/vllm/pull/64883) | merged | [ROCm][Perf][DSv4.1] Mono: tuned K2 FFN seam at TP4 / TP8 | `tests/models/test_dsv41_mono_numerics.py`, `vllm/models/deepseek_v41/amd/mono/layer.py`, `vllm/models/deepseek_v41/amd/mono/README.md` |
| 2026-11-12 | [#65373](https://github.com/vllm-project/vllm/pull/65373) | merged | Share DeepSeek V4.1 CPU KV across TP ranks | `tests/models/test_deepseek_v41_pcp.py`, `vllm/models/deepseek_v41/compressor.py` |
| 2026-11-13 | [#65461](https://github.com/vllm-project/vllm/pull/65461) | merged | [ROCm][Perf][DSv4.1] Mono: merge K2(l) and K1(l + 1) into one launch at TP8 | `vllm/models/deepseek_v41/amd/mono/layer.py`, `vllm/models/deepseek_v41/amd/mono/runner.py`, `tests/models/test_dsv41_mono_layers.py` |
| 2026-11-13 | [#67378](https://github.com/vllm-project/vllm/pull/67378) | merged | [ROCm][Docs] Add DeepSeek-V4.1-Flash MI355X DP2 AgentX preset with UMBP KV offload | `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` |
| 2026-11-13 | [#57985](https://github.com/vllm-project/vllm/pull/57985) | merged | [Model] Extend device-side mm normalization to DeepSeekV4 Vision / DeepSeekV41 | `tests/models/multimodal/processing/test_deepseek_v4_vl.py`, `vllm/models/deepseek_v4/common/mm_preprocess.py`, `vllm/models/deepseek_v41/common/mm_preprocess.py` |
| 2026-11-13 | [#63106](https://github.com/vllm-project/vllm/pull/63106) | merged | [Feature][DSv4.1] Support arbitrary pipeline stage partitions | `vllm/models/deepseek_v41/nvidia/pipeline.py`, `vllm/models/deepseek_v41/nvidia/model.py`, `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py` |
| 2026-11-13 | [#61395](https://github.com/vllm-project/vllm/pull/61395) | merged | [EPLB] Support heterogeneous DeepSeek V4/V4.1 DSpark draft experts | `tests/models/test_deepseek_v4_mega_moe.py`, `vllm/models/deepseek_v41/nvidia/dspark.py`, `vllm/models/deepseek_v4/common/eplb_util.py` |
| 2026-11-14 | [#64827](https://github.com/vllm-project/vllm/pull/64827) | merged | [DeepSeek-V4] Warm the DeepGEMM kernels DeepSeek-V4/V4.1 JIT-compile at runtime | `vllm/models/deepseek_v4/nvidia/model.py`, `vllm/models/deepseek_v41/nvidia/model.py` |
| 2026-11-15 | [#67377](https://github.com/vllm-project/vllm/pull/67377) | merged | [Perf][ROCm][DSv4.1] DeepSeek-V4.1-Flash: dense MXFP8 GEMMs and wo_a on AITER's tuned FlyDSL kernels, and a faster MXFP8 activation quant (MI355X) | `vllm/models/deepseek_v41/amd/mono_decode.py`, `tests/models/test_dsv41_mono_numerics.py` |
| 2026-11-15 | [#65992](https://github.com/vllm-project/vllm/pull/65992) | merged | [ROCm][DSv4.1][Perf] Run the fused mHC seams as AITER's single-launch HIP Mega-MHC | `vllm/models/deepseek_v41/amd/model.py`, `vllm/model_executor/layers/mhc.py`, `vllm/models/deepseek_v41/amd/mhc.py` |
| 2026-11-15 | [#65926](https://github.com/vllm-project/vllm/pull/65926) | merged | [Bugfix][DSv4.1] Use int64 row offsets in the K-cache gather kernels | `vllm/models/deepseek_v41/common/ops/cache_utils.py` |
| 2026-11-15 | [#66842](https://github.com/vllm-project/vllm/pull/66842) | merged | [ROCm][DeepSeek-V4.1] Enable eager prefill context parallel for DeepSeek-V4.1-Flash | `tests/models/test_deepseek_v41_pcp.py`, `vllm/models/deepseek_v41/amd/model.py`, `vllm/models/deepseek_v41/amd/rocm.py` |
| 2026-11-15 | [#67805](https://github.com/vllm-project/vllm/pull/67805) | merged | [ROCm][Perf][DSv4.1] Sort Engram host lookups by table offset on MI355X | `vllm/models/deepseek_v41/common/engram.py` |
| 2026-11-16 | [#67586](https://github.com/vllm-project/vllm/pull/67586) | merged | [ROCm][Docs] Add DeepSeek-V4.1-Flash MI300X AgentX preset | `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` |
| 2026-11-16 | [#67853](https://github.com/vllm-project/vllm/pull/67853) | merged | [ROCm][DSv4.1][Perf] Always use the unfolded layer-0 mHC entry on gfx942 | `vllm/models/deepseek_v41/amd/model.py`, `vllm/models/deepseek_v41/amd/mono_decode.py` |
| 2026-11-16 | [#66497](https://github.com/vllm-project/vllm/pull/66497) | merged | [Model][DSv4.1] DeepSeek-V4.1 on A100 (SM80) and H100 (SM90) | `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/mhc.py`, `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/sparse_mla.py`, `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/all_reduce.py` |
| 2026-11-16 | [#68005](https://github.com/vllm-project/vllm/pull/68005) | merged | [Bugfix][DSv4.1] Import the SM80/SM90 metadata builders lazily | `vllm/models/deepseek_v41/nvidia/specialized_decode/runtime/metadata_graphs.py`, `tests/models/deepseek_v41/nvidia/specialized_decode/test_metadata_graph_state.py` |
| 2026-11-17 | [#65656](https://github.com/vllm-project/vllm/pull/65656) | merged | [Perf][DSV4.1] Accelerate candidate prefill and decode with CuTe | `vllm/models/deepseek_v41/nvidia/ops/candidate_paged_logits.py`, `vllm/models/deepseek_v41/nvidia/ops/candidate_indexer.py`, `tests/models/deepseek_v41/nvidia/test_candidate_indexer.py` |
| 2026-11-17 | [#68109](https://github.com/vllm-project/vllm/pull/68109) | merged | [Recipe] Make the DeepSeek-V4.1-Flash and Kimi-K3 AgentX presets opt-in | `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` |
| 2026-11-17 | [#67896](https://github.com/vllm-project/vllm/pull/67896) | merged | [Bugfix] Avoid read-only NumPy warnings in DeepSeek-V4.1/v41 image prepro | `vllm/models/deepseek_v4/common/mm_preprocess.py`, `vllm/models/deepseek_v41/common/mm_preprocess.py` |
| 2026-11-17 | [#67540](https://github.com/vllm-project/vllm/pull/67540) | merged | [ROCm][Perf][DSv4.1] Mono decode at tensor parallel size 8 on gfx942 | `tests/kernels/models/amd/test_dsv41_mono_gfx942.py`, `vllm/models/deepseek_v41/amd/mono/weights942.py`, `tests/models/test_dsv41_mono_numerics.py` |
| 2026-11-18 | [#65595](https://github.com/vllm-project/vllm/pull/65595) | merged | [ROCm][DSv4.1] Share Engram host tables across DP ranks with HIP VMM | `vllm/models/deepseek_v41/amd/ops/engram_host_table.py`, `vllm/models/deepseek_v41/common/engram.py`, `vllm/config/engram.py` |
| 2026-11-18 | [#67906](https://github.com/vllm-project/vllm/pull/67906) | merged | [ROCm][Perf][DSv4.1] Fuse the MXFP8 input quant of fused_wqa_wkv and the shared expert into their producers | `tests/kernels/models/amd/test_dsv41_mxfp8_input_fusion.py`, `vllm/models/deepseek_v4/amd/silu_and_mul_mxfp8.py`, `vllm/models/deepseek_v41/amd/mhc.py` |
| 2026-11-18 | [#67936](https://github.com/vllm-project/vllm/pull/67936) | merged | [ROCm][Bugfix][DSv4.1] Build the gfx942 top-512 extension from a copy in its build directory | `vllm/models/deepseek_v41/amd/ops/topk.py`, `tests/kernels/models/amd/test_dsv41_gfx942_topk.py` |
| 2026-11-18 | [#68097](https://github.com/vllm-project/vllm/pull/68097) | merged | [Perf] Optimize DeepSeek V4/V4.1 vision operations with Triton kernels | `vllm/models/deepseek_v4/common/ops/vision.py`, `tests/models/test_deepseek_v4_vl.py`, `vllm/models/deepseek_v4/common/vision.py` |
| 2026-11-18 | [#68391](https://github.com/vllm-project/vllm/pull/68391) | merged | [ROCm][CI][Test] Spawn the workers in the DSv4.1 mono merge AB test | `tests/models/test_dsv41_mono_layers.py` |
| 2026-11-18 | [#68211](https://github.com/vllm-project/vllm/pull/68211) | merged | [Frontend][DeepSeek-V4.1] Render tool search like deepseek-recipe | `vllm/tokenizers/deepseek_v41.py`, `tests/tokenizers_/test_deepseek_v41.py`, `tests/tokenizers_/fixtures/deepseek_v41/tool_search_references.txt` |
| 2026-11-19 | [#68556](https://github.com/vllm-project/vllm/pull/68556) | merged | [Recipe] DeepSeek-V4.1-Flash: GB300 Dynamo AgentX presets from InferenceX #5015 | `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` |
| 2026-11-19 | [#67364](https://github.com/vllm-project/vllm/pull/67364) | merged | [ROCm][Perf][DSv4.1] Insert the compressed KV cache inside the compression launch | `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py`, `tests/models/test_dsv41_mono_decode.py`, `vllm/models/deepseek_v41/compressor.py` |
| 2026-11-19 | [#67365](https://github.com/vllm-project/vllm/pull/67365) | merged | [ROCm][Perf][DSv4.1] Pack the decode sparse-MLA ragged top-k in one launch from the MXFP4 indexer's row bounds | `vllm/models/deepseek_v41/amd/rocm.py`, `tests/kernels/models/amd/test_dsv41_gfx942_decode_meta.py` |
| 2026-11-20 | [#60153](https://github.com/vllm-project/vllm/pull/60153) | merged | [ROCm][DSv4.1][Perf] Fuse the gfx942 mHC seam in the V4.1 AMD model | `vllm/models/deepseek_v41/amd/mhc.py`, `vllm/models/deepseek_v41/amd/model.py` |
| 2026-11-20 | [#67539](https://github.com/vllm-project/vllm/pull/67539) | merged | [Feature][DSv4.1] Engram pool: split Engram tables across engines over NVLink or RDMA | `vllm/models/deepseek_v41/nvidia/ops/engram_pool.py`, `vllm/models/deepseek_v41/common/engram.py`, `vllm/models/deepseek_v41/nvidia/ops/engram_fabric_table.py` |
| 2026-11-21 | [#69023](https://github.com/vllm-project/vllm/pull/69023) | merged | [Bugfix][DSv4.1] Read the DSpark draft's native mega MoE flag from its layers | `vllm/models/deepseek_v41/nvidia/specialized_decode/runtime/draft.py` |
| 2026-11-23 | [#69446](https://github.com/vllm-project/vllm/pull/69446) | merged | [Bugfix][DSv4.1] Keep MXFP8 linear weights in FP8 on SM90 at TP1 | `tests/models/deepseek_v41/nvidia/test_quantization.py`, `vllm/models/deepseek_v41/nvidia/quantization.py` |
| 2026-11-24 | [#69752](https://github.com/vllm-project/vllm/pull/69752) | merged | [ROCm][Docs] DeepSeek-V4.1-Flash: MI355X AgentX TP and DP presets from InferenceX #5195 | `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` |
| 2026-11-25 | [#69707](https://github.com/vllm-project/vllm/pull/69707) | merged | [CI][ROCm][DSv4.1] Pool 16 decode pairs at TP8 in the mono layers test | `tests/models/test_dsv41_mono_layers.py` |
| 2026-11-25 | [#65555](https://github.com/vllm-project/vllm/pull/65555) | merged | [ROCm][DSv4.1] Score the sparse-indexer prefill on ShardQ token slices | `vllm/models/deepseek_v41/amd/rocm.py`, `tests/kernels/attention/test_rocm_dsv41_indexer_shardq.py` |
| 2026-11-27 | [#70067](https://github.com/vllm-project/vllm/pull/70067) | merged | [Bugfix][DSv4.1] Avoid GPU CPU sync in eager _build_image_span | `tests/models/test_deepseek_v4_vl.py`, `vllm/models/deepseek_v41/common/vl_cudagraph.py` |
| 2026-11-27 | [#64435](https://github.com/vllm-project/vllm/pull/64435) | merged | [DSv4.1][PCP] Support image input | `tests/distributed/test_deepseek_v41_multimodal_pcp.py`, `vllm/v1/worker/gpu/model_states/default.py`, `vllm/v1/worker/gpu/pcp_manager.py` |
| 2026-11-27 | [#70271](https://github.com/vllm-project/vllm/pull/70271) | merged | [Rust Frontend][DeepSeek V4.1] Encode special-token spellings in client text as plain text | `rust/src/chat/src/renderer/deepseek_v41/tests.rs`, `rust/src/chat/src/renderer/deepseek_v41/mod.rs`, `rust/src/chat/src/renderer/deepseek_v4/mod.rs` |
| 2026-11-28 | [#68468](https://github.com/vllm-project/vllm/pull/68468) | merged | [Bugfix][DeepSeek v4.1] Align with `deepseek-recipe`: treat special tokens as plain text when part of user message or content read | `tests/tokenizers_/test_deepseek_v41.py`, `vllm/tokenizers/deepseek_v41.py`, `vllm/tokenizers/deepseek_v41_encoding.py` |
| 2026-11-29 | [#70258](https://github.com/vllm-project/vllm/pull/70258) | merged | [ROCm][Perf][DSv4.1] Support dynamic EPLB with AITER MegaMoE | `vllm/models/deepseek_v4/amd/mega_moe.py`, `tests/models/test_deepseek_v4_aiter_mega_moe.py`, `vllm/models/deepseek_v4/amd/model.py` |
| 2026-11-30 | [#70867](https://github.com/vllm-project/vllm/pull/70867) | merged | [Bugfix][DeepSeek-V4.1] Use Rubin's K=64 block-scaled MMA in specialized-decode routed-expert GEMMs | `vllm/models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_gemm_cute.py` |
| 2026-12-02 | [#67930](https://github.com/vllm-project/vllm/pull/67930) | merged | [Doc][ROCm] DeepSeek-V4.1-Flash: enable adaptive DSpark verification on MI300X, MI325X, MI350X and MI355X | `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` |
| 2026-12-03 | [#68033](https://github.com/vllm-project/vllm/pull/68033) | merged | [ROCm][DSv4.1] gfx942 large-step MoE for decode steps above the mono limit | `tests/kernels/models/amd/test_dsv41_largestep_moe.py`, `vllm/models/deepseek_v41/amd/largestep/moe_ug.py`, `vllm/models/deepseek_v41/amd/largestep/moe_down.py` |
| 2026-12-04 | [#71677](https://github.com/vllm-project/vllm/pull/71677) | merged | [ROCm] DSv4.1 mono: merge K2(l) + K1(l+1) at TP4 | `tests/models/test_dsv41_mono_layers.py`, `vllm/models/deepseek_v41/amd/mono_decode.py` |
| 2026-12-04 | [#71525](https://github.com/vllm-project/vllm/pull/71525) | merged | [ROCm][Perf][DSv4.1] Use MHCPostOp for the DSpark draft's last post-mix | `tests/models/test_dsv41_mono_decode.py`, `vllm/models/deepseek_v41/amd/dspark.py` |
| 2026-12-04 | [#71560](https://github.com/vllm-project/vllm/pull/71560) | merged | [ROCm][Perf][DSv4.1] Build the SWA decode metadata in one or two launches at any batch size on gfx950 | `vllm/models/deepseek_v41/amd/ops/swa_decode_meta.py`, `tests/models/test_dsv41_mono_decode.py`, `tests/kernels/models/amd/test_dsv41_gfx942_decode_meta.py` |
| 2026-12-04 | [#68189](https://github.com/vllm-project/vllm/pull/68189) | merged | [Bugfix][ROCm][DSv4.1] Fix online fp8_per_channel on gfx942 with and without --monokernel | `tests/models/test_dsv41_mono_decode.py`, `tests/models/test_dsv41_mono_layers.py`, `vllm/models/deepseek_v41/amd/mono_decode.py` |
| 2026-12-04 | [#61962](https://github.com/vllm-project/vllm/pull/61962) | merged | [AMD][DSV4.1Flash] Quantize MoE activations to MXFP8 before the MoRI dispatch | `vllm/models/deepseek_v4/quant_config.py`, `vllm/models/deepseek_v41/quant_config.py`, `vllm/models/deepseek_v4/amd/model.py` |
| 2026-12-04 | [#71581](https://github.com/vllm-project/vllm/pull/71581) | merged | [ROCm][Perf][DSv4.1] DSpark context KV: one stacked WKV GEMM and a KV-only insert | `vllm/models/deepseek_v41/amd/dspark.py`, `vllm/models/deepseek_v4/common/spec_decode.py`, `vllm/models/deepseek_v4/nvidia/dspark.py` |
| 2026-12-06 | [#67560](https://github.com/vllm-project/vllm/pull/67560) | merged | [ROCm][DSv4.1] Enable Tensor scale FP8 KV Cache for Sparse MLA of Mono Kernel | `vllm/models/deepseek_v41/amd/mono/attention/back.py`, `vllm/models/deepseek_v41/amd/mono/attention/front.py`, `tests/models/test_dsv41_mono_numerics.py` |
| 2026-12-07 | [#69415](https://github.com/vllm-project/vllm/pull/69415) | merged | [ROCm][Feat] Initial support for amd-kernels integration and add routes for DeepSeek-V4.1-Flash DEP8 path | `vllm/models/deepseek_v41/amd/akr_mhc.py`, `tests/models/deepseek_v41/amd/test_amd_kernels_routes_gpu.py`, `vllm/models/deepseek_v41/amd/akr_attn.py` |
| 2026-12-07 | [#72441](https://github.com/vllm-project/vllm/pull/72441) | merged | [ROCm][DSv4.1] Import amd_kernels in akr_experts.post_load only when a layer needs it | `vllm/models/deepseek_v41/amd/akr_experts.py` |
| 2026-12-07 | [#72065](https://github.com/vllm-project/vllm/pull/72065) | merged | [ROCm][DSv4.1] Cache compiled launchers in gfx942 large-step MoE | `vllm/models/deepseek_v41/amd/largestep/moe.py`, `tests/kernels/models/amd/test_dsv41_largestep_moe.py` |
| 2026-12-08 | [#68124](https://github.com/vllm-project/vllm/pull/68124) | merged | [ROCm][Perf][DSv4.1] Mono: tuned K1/K2 for every compress ratio at TP2 | `tests/models/test_dsv41_mono_numerics.py`, `vllm/models/deepseek_v41/amd/mono/README.md`, `vllm/models/deepseek_v41/amd/mono/layer.py` |
| 2026-12-08 | [#72621](https://github.com/vllm-project/vllm/pull/72621) | merged | [ROCm][Bugfix][DSv4.1] Keep the amd_kernels indexer route's skip_decode within its own call | `vllm/models/deepseek_v41/amd/rocm.py`, `tests/models/deepseek_v41/amd/test_amd_kernels_routes.py` |
| 2026-12-08 | [#72155](https://github.com/vllm-project/vllm/pull/72155) | merged | [ROCm][Tests] Harden the DSv41 decode kernel tests and run them on MI355 | `tests/models/test_dsv41_mono_numerics.py`, `tests/kernels/models/amd/test_dsv41_gfx942_fused_markov.py` |
| 2026-12-08 | [#72023](https://github.com/vllm-project/vllm/pull/72023) | merged | [ROCm][Perf][DSv4.1] Faster DSv4.1 mono decode: fp8_e4m3 KV, merged K2+K1, K2 seam, DSpark draft fusions, step glue and fused LM head | `vllm/models/deepseek_v41/amd/mono/lm_head/kernels.py`, `vllm/models/deepseek_v41/amd/mono/stages/moe.py`, `vllm/models/deepseek_v41/amd/mono/draft_head.py` |
| 2026-12-08 | [#72131](https://github.com/vllm-project/vllm/pull/72131) | merged | [PP] Send sequence-parallel shards between stages for DeepSeek-V3.2/V4/V4.1, MiniMax-M3 and Step5 | `vllm/models/minimax_m3/nvidia/model.py`, `vllm/models/step5/nvidia/model.py`, `vllm/models/deepseek_v32/nvidia/model.py` |
| 2026-12-09 | [#72383](https://github.com/vllm-project/vllm/pull/72383) | merged | [ROCm][Perf][DSv4.1] Support EPLB initial placement for static mode and add expert placement plan for DeepSeek-V4.1-Flash | `tests/models/deepseek_v41/amd/test_expert_placement.py`, `vllm/models/deepseek_v41/amd/expert_placement_plan.py`, `vllm/models/deepseek_v41/amd/expert_counts.py` |
| 2026-12-09 | [#72941](https://github.com/vllm-project/vllm/pull/72941) | merged | [ROCm][Docs] DeepSeek-V4.1-Flash: MI300X and MI325X AgentX presets from InferenceX #5046 and #5395 | `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` |
| 2026-12-11 | [#72408](https://github.com/vllm-project/vllm/pull/72408) | merged | [ROCm][CI] Trim the amd-kernels route tests for DeepSeek-V4.1-Flash and run them in CI | `tests/models/deepseek_v41/amd/test_amd_kernels_routes.py`, `tests/model_executor/test_amd_kernels_routes.py` |
| 2026-12-12 | [#71891](https://github.com/vllm-project/vllm/pull/71891) | merged | [Recipe][ROCm] DeepSeek-V4.1-Flash MI355X AgentX PD disaggregation over Mooncake (main nightly) | `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` |
| 2026-12-14 | [#74276](https://github.com/vllm-project/vllm/pull/74276) | merged | [Recipe] DeepSeek-V4.1-Flash: add the 1214 checkpoint as an opt-in variant | `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` |
| 2026-12-15 | [#61746](https://github.com/vllm-project/vllm/pull/61746) | merged | [Feature][DSv4.1][NIXL] Enable PCP Prefill with NIXL P/D | `tests/models/test_deepseek_v41_pcp.py`, `vllm/models/deepseek_v41/nvidia/model.py` |
| 2026-12-15 | [#74531](https://github.com/vllm-project/vllm/pull/74531) | merged | [ROCm][Perf][DSv4.1] Let the DSpark draft MoE layers join EPLB on ROCm | `vllm/models/deepseek_v41/amd/dspark.py` |
| 2026-12-15 | [#71505](https://github.com/vllm-project/vllm/pull/71505) | merged | [ROCm][Perf][DSv4.1] Mono: TP4/TP8 decode seam mailbox, fused LM-head tail and step glue | `vllm/models/deepseek_v41/amd/mono/lm_head/merged.py`, `tests/models/test_dsv41_mono_step_glue.py`, `tests/models/test_dsv41_mono_head_merged.py` |
| 2026-12-15 | [#74682](https://github.com/vllm-project/vllm/pull/74682) | merged | [Bugfix][ROCm][DeepSeek-V4.1] Fix the QX8B scratch test on gfx942 | `tests/models/test_dsv41_mono_decode.py` |
| 2026-12-15 | [#74662](https://github.com/vllm-project/vllm/pull/74662) | merged | [CI][ROCm][DSv4.1] Fix flaky mono decode layers test on MI355 by widening the tie band | `tests/models/test_dsv41_mono_layers.py` |
| 2026-12-16 | [#74478](https://github.com/vllm-project/vllm/pull/74478) | merged | [Feature][DSv4.1] Enable PCP with Mooncake P/D on CUDA | `tests/models/test_deepseek_v41_pcp.py`, `vllm/models/deepseek_v41/nvidia/model.py` |
| 2026-12-16 | [#74797](https://github.com/vllm-project/vllm/pull/74797) | merged | [Recipe][ROCm] DeepSeek-V4.1-Flash: MI355X AgentX presets on the main nightly (InferenceX #5603) | `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` |
| 2026-12-16 | [#74658](https://github.com/vllm-project/vllm/pull/74658) | merged | [Model][DSv4.1] Restore the stock path on SM90 | `vllm/models/deepseek_v41/nvidia/ops/mhc.py`, `tests/models/deepseek_v41/nvidia/test_mhc_dispatch.py`, `vllm/models/deepseek_v41/nvidia/quantization.py` |
| 2026-12-16 | [#73132](https://github.com/vllm-project/vllm/pull/73132) | merged | [ROCm][Perf][DSv4.1] Mono: merge K2(l) + K1(l+1) at TP2 | `tests/models/test_dsv41_mono_layers.py`, `vllm/models/deepseek_v41/amd/mono/README.md`, `vllm/models/deepseek_v41/amd/mono_decode.py` |
| 2026-12-17 | [#74951](https://github.com/vllm-project/vllm/pull/74951) | merged | [Bugfix][Frontend] Preserve DeepSeek V4.1 grounding tokens in replayed tool arguments | `tests/tokenizers_/test_deepseek_v41.py`, `vllm/tokenizers/deepseek_v41.py`, `rust/src/chat/src/renderer/deepseek_v41/tests.rs` |
| 2026-12-17 | [#64364](https://github.com/vllm-project/vllm/pull/64364) | merged | [Perf][DSv4.1] Improve the TP4 concurrency-1 specialized decode | `vllm/models/deepseek_v41/nvidia/specialized_decode/attention/sparse_mla_cute.py`, `vllm/models/deepseek_v41/nvidia/specialized_decode/attention/sparse_topk_small.cu`, `vllm/models/deepseek_v41/nvidia/specialized_decode/attention/step.py` |
| 2026-12-18 | [#74922](https://github.com/vllm-project/vllm/pull/74922) | merged | [ROCm][Perf][DSv4.1] Mono: faster TP8 decode layer on gfx942 (MI300X) | `vllm/models/deepseek_v41/amd/mono/stages/moe.py`, `tests/kernels/models/amd/test_dsv41_mono_gfx942.py`, `vllm/models/deepseek_v41/amd/mono/attention/back.py` |
| 2026-12-18 | [#75493](https://github.com/vllm-project/vllm/pull/75493) | merged | [Rust Frontend] Render DeepSeek V4 and V4.1 developer messages as deepseek-recipe does | `rust/src/chat/src/renderer/deepseek_v41/tests.rs`, `rust/src/chat/src/renderer/deepseek_v4/tests.rs`, `rust/src/chat/src/renderer/deepseek_v4/fixtures/test_output_developer_tools.txt` |
| 2026-12-18 | [#75666](https://github.com/vllm-project/vllm/pull/75666) | merged | [CI][ROCm][DSv4.1] Fix flaky merged-launch check on MI355 with a reproducible top-k | `tests/models/test_dsv41_mono_layers.py` |
| 2026-12-19 | [#73133](https://github.com/vllm-project/vllm/pull/73133) | merged | [ROCm][Perf][DSv4.1] Opt-in FP8 target LM head shared with the DSpark | `vllm/models/deepseek_v41/amd/model.py` |
| 2026-12-21 | [#76078](https://github.com/vllm-project/vllm/pull/76078) | merged | [Recipe][ROCm] DeepSeek-V4.1-Flash: MI355X AgentX DEP8 to 1280 with lpt_2d EPLB and Router 0.1.18.1 (InferenceX #5416) | `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` |
| 2026-12-21 | [#75188](https://github.com/vllm-project/vllm/pull/75188) | merged | [ROCm][Perf][DSv4.1] Vectorize the MegaMoE EPLB expert placement kernel over top-k | `vllm/models/deepseek_v4/amd/mega_moe.py`, `tests/models/test_deepseek_v4_aiter_mega_moe.py` |
| 2026-12-21 | [#75924](https://github.com/vllm-project/vllm/pull/75924) | merged | [CI][Test] Add missing activation clamp field to DeepSeek V4.1 Marlin test config | `tests/models/deepseek_v41/nvidia/test_quantization.py` |
| 2026-12-21 | [#74939](https://github.com/vllm-project/vllm/pull/74939) | merged | [Bugfix][Fast Start] Fix DeepSeek-V4.1 pre-processed weight loading compatibility | `vllm/models/deepseek_v41/common/engram.py`, `vllm/models/deepseek_v41/nvidia/model.py`, `vllm/models/deepseek_v41/nvidia/ops/fused_markov.py` |
| 2026-12-21 | [#73759](https://github.com/vllm-project/vllm/pull/73759) | merged | [ROCm][Perf][DSv4.1] Mono: index projections in K1, TP-sharded Markov sampling, TP8 tag-free seam | `vllm/models/deepseek_v41/amd/mono/draft_head_sampled.py`, `tests/models/test_dsv41_mono_k1_extras.py`, `tests/models/test_dsv41_mono_numerics.py` |
| 2026-12-21 | [#67368](https://github.com/vllm-project/vllm/pull/67368) | merged | [ROCm][Perf][DSv4.1] Compute the indexer head weights inside the MXFP4 Q quant launch | `tests/models/test_dsv41_mono_decode.py`, `vllm/models/deepseek_v41/amd/rocm.py`, `vllm/models/deepseek_v41/attention.py` |
| 2026-12-22 | [#75813](https://github.com/vllm-project/vllm/pull/75813) | merged | [Perf][Kernel][DSv4.1] Run the CuTe DSL mHC boundary on SM90 and clean Ampere obsolete kernels | `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/mhc.py`, `vllm/models/deepseek_v41/nvidia/ops/mhc.py`, `tests/models/deepseek_v41/nvidia/specialized_decode/ampere/test_all_gather.py` |
| 2026-12-22 | [#75197](https://github.com/vllm-project/vllm/pull/75197) | merged | [ROCm][Perf][DSv4.1] Fuse EPLB routes into the amd-kernels router | `tests/models/deepseek_v41/amd/test_amd_kernels_routes.py`, `tests/models/test_deepseek_v4_aiter_mega_moe.py`, `vllm/models/deepseek_v4/amd/mega_moe.py` |
| 2026-12-24 | [#76311](https://github.com/vllm-project/vllm/pull/76311) | merged | [Perf][DSv4.1][PCP] Size compressor tail gathers by active segments | `vllm/models/deepseek_v41/nvidia/model_state.py`, `vllm/models/deepseek_v41/compressor.py` |
| 2026-12-24 | [#77451](https://github.com/vllm-project/vllm/pull/77451) | merged | [Bugfix][Frontend] Emit assistant header for leading system messages in DeepSeek-V4.1 | `tests/tokenizers_/test_deepseek_v41.py`, `vllm/tokenizers/deepseek_v41_encoding.py` |

## Per-PR Diff Audit Cards

### PR #56208 - [Model][Frontend] Support DeepSeek-V4.1-Flash in Rust and Python frontends

- Link: https://github.com/vllm-project/vllm/pull/56208
- Status/date: merged / 2026-09-10
- Trace source: `git log --name-only -- <model-files>` found it through `tests/parser/engine/test_deepseek_v41.py`, `tests/tokenizers_/fixtures/deepseek_v41/test_output_1.txt`, `tests/tokenizers_/fixtures/deepseek_v41/test_output_2.txt`, `tests/tokenizers_/test_deepseek_v41.py`, `vllm/parser/deepseek_v4.py` and 10 files; associated commits `b47b01cf3383`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 52 files, +2986/-113, 3929 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/tokenizers/deepseek_v41_encoding.py` added +577/-0 (577 lines); hunks: -0,0 +1,577; symbols: to_json, tools_from_openai_format, tool_calls_from_openai_format, merge_tool_messages, touching `to_json, tools_from_openai_format, tool_calls_from_openai_format`; `tests/tokenizers_/test_deepseek_v41.py` added +169/-0 (169 lines); hunks: -0,0 +1,169; symbols: render, test_reference_encoder_fixtures, test_numeric_reasoning_effort, test_invalid_effort_is_a_request_error, touching `render, test_reference_encoder_fixtures, test_numeric_reasoning_effort`; `vllm/tokenizers/deepseek_v41.py` added +121/-0 (121 lines); hunks: -0,0 +1,121; symbols: _normalize_messages, get_deepseek_v41_tokenizer, _DeepseekV41Tokenizer, apply_chat_template, touching `_normalize_messages, get_deepseek_v41_tokenizer, _DeepseekV41Tokenizer`; `vllm/transformers_utils/configs/deepseek_v41.py` added +76/-0 (76 lines); hunks: -0,0 +1,76; symbols: DeepseekV41Config, __init__, touching `DeepseekV41Config, __init__`.
- Code diff details:
  - `vllm/tokenizers/deepseek_v41_encoding.py` added +577/-0 (577 lines); hunks: -0,0 +1,577; symbols: to_json, tools_from_openai_format, tool_calls_from_openai_format, merge_tool_messages
  - `tests/tokenizers_/test_deepseek_v41.py` added +169/-0 (169 lines); hunks: -0,0 +1,169; symbols: render, test_reference_encoder_fixtures, test_numeric_reasoning_effort, test_invalid_effort_is_a_request_error
  - `vllm/tokenizers/deepseek_v41.py` added +121/-0 (121 lines); hunks: -0,0 +1,121; symbols: _normalize_messages, get_deepseek_v41_tokenizer, _DeepseekV41Tokenizer, apply_chat_template
  - `vllm/transformers_utils/configs/deepseek_v41.py` added +76/-0 (76 lines); hunks: -0,0 +1,76; symbols: DeepseekV41Config, __init__
  - `tests/tokenizers_/fixtures/deepseek_v41/test_output_1.txt` added +38/-0 (38 lines); hunks: -0,0 +1,38
- Key code excerpts:

```diff
diff -- vllm/tokenizers/deepseek_v41_encoding.py
@@ -0,0 +1,577 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# ruff: noqa
+"""Text encoding adapted from the DeepSeek V4.1 reference encoder.
+Message normalization and serving controls live in deepseek_v41.py.
+"""
diff -- tests/tokenizers_/test_deepseek_v41.py
@@ -0,0 +1,169 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import copy
+import json
+from pathlib import Path
+import pytest
diff -- vllm/tokenizers/deepseek_v41.py
@@ -0,0 +1,121 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/tokenizers/deepseek_v41_encoding.py` added +577/-0; `vllm/tokenizers/deepseek_v41.py` added +121/-0; `vllm/transformers_utils/configs/deepseek_v41.py` added +76/-0; `vllm/reasoning/deepseek_v41_engine_reasoning_parser.py` added +6/-0
  - tests: `tests/tokenizers_/test_deepseek_v41.py` added +169/-0; `tests/tokenizers_/fixtures/deepseek_v41/test_output_1.txt` added +38/-0; `tests/tokenizers_/fixtures/deepseek_v41/test_output_2.txt` added +3/-0; `tests/parser/engine/test_deepseek_v41.py` added +146/-0
- Risk and verification: The diff ships test coverage in `rust/src/chat/tests/roundtrip.rs`, `tests/parser/engine/test_deepseek_v41.py`, `tests/tokenizers_/fixtures/deepseek_v41/test_output_1.txt`, `tests/tokenizers_/fixtures/deepseek_v41/test_output_2.txt`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #56228 - [Model] DeepSeek-V4.1-Flash Model Definitions

- Link: https://github.com/vllm-project/vllm/pull/56228
- Status/date: merged / 2026-09-10
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v4_mega_moe.py`, `vllm/models/deepseek_v4/common/ops/fused_inv_rope_fp8_quant.py`, `vllm/models/deepseek_v4/common/vision.py`, `vllm/models/deepseek_v4/nvidia/model.py`, `vllm/models/deepseek_v4/nvidia/ops/fused_indexer_q_cutedsl.py` and 6 files; associated commits `9b959b86577c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 47 files, +12902/-196, 14210 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v4_1/nvidia/model.py` added +1111/-0 (1111 lines); hunks: -0,0 +1,1111; symbols: DeepseekV4MoE, __init__, _select_dsv4_attn_cls, for, touching `DeepseekV4MoE, __init__, _select_dsv4_attn_cls`; `vllm/models/deepseek_v4_1/amd/model.py` added +1086/-0 (1086 lines); hunks: -0,0 +1,1086; symbols: DeepseekV4MoE, __init__, _select_dsv4_attn_cls, _use_sequence_parallel, touching `DeepseekV4MoE, __init__, _select_dsv4_attn_cls`; `vllm/models/deepseek_v4_1/amd/vl_model.py` added +357/-0 (357 lines); hunks: -0,0 +1,357; symbols: DeepseekV4VLImagePixelInputs, _make_deepseek_v4_vl_weights_mapper, DeepseekV41ForCausalLM, get_placeholder_str, touching `DeepseekV4VLImagePixelInputs, _make_deepseek_v4_vl_weights_mapper, DeepseekV41ForCausalLM`; `vllm/models/deepseek_v4_1/nvidia/vl_model.py` added +357/-0 (357 lines); hunks: -0,0 +1,357; symbols: DeepseekV4VLImagePixelInputs, _make_deepseek_v4_vl_weights_mapper, DeepseekV41ForCausalLM, get_placeholder_str, touching `DeepseekV4VLImagePixelInputs, _make_deepseek_v4_vl_weights_mapper, DeepseekV41ForCausalLM`.
- Code diff details:
  - `vllm/models/deepseek_v4_1/nvidia/model.py` added +1111/-0 (1111 lines); hunks: -0,0 +1,1111; symbols: DeepseekV4MoE, __init__, _select_dsv4_attn_cls, for
  - `vllm/models/deepseek_v4_1/amd/model.py` added +1086/-0 (1086 lines); hunks: -0,0 +1,1086; symbols: DeepseekV4MoE, __init__, _select_dsv4_attn_cls, _use_sequence_parallel
  - `vllm/models/deepseek_v4_1/amd/vl_model.py` added +357/-0 (357 lines); hunks: -0,0 +1,357; symbols: DeepseekV4VLImagePixelInputs, _make_deepseek_v4_vl_weights_mapper, DeepseekV41ForCausalLM, get_placeholder_str
  - `vllm/models/deepseek_v4_1/nvidia/vl_model.py` added +357/-0 (357 lines); hunks: -0,0 +1,357; symbols: DeepseekV4VLImagePixelInputs, _make_deepseek_v4_vl_weights_mapper, DeepseekV41ForCausalLM, get_placeholder_str
  - `vllm/models/deepseek_v4/common/ops/fused_inv_rope_fp8_quant.py` modified +105/-70 (175 lines); hunks: -32,37 +32,39 @@ class CompileKey:; -74,8 +76,8 @@ def kernel(; symbols: CompileKey, varies, kernel
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v4_1/nvidia/model.py
@@ -0,0 +1,1111 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import typing
+from collections.abc import Callable, Iterable
+from itertools import islice
+import regex as re
diff -- vllm/models/deepseek_v4_1/amd/model.py
@@ -0,0 +1,1086 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import typing
+from collections.abc import Callable, Iterable
+from itertools import islice
+import regex as re
diff -- vllm/models/deepseek_v4_1/amd/vl_model.py
@@ -0,0 +1,357 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v4_1/nvidia/model.py` added +1111/-0; `vllm/models/deepseek_v4_1/amd/model.py` added +1086/-0; `vllm/models/deepseek_v4_1/amd/vl_model.py` added +357/-0; `vllm/models/deepseek_v4_1/nvidia/vl_model.py` added +357/-0; `vllm/models/deepseek_v4/common/ops/fused_inv_rope_fp8_quant.py` modified +105/-70; `vllm/models/deepseek_v4/common/vision.py` modified +93/-2
  - tests: `tests/models/test_deepseek_v4_mega_moe.py` modified +47/-11
- Risk and verification: The diff ships test coverage in `tests/models/test_deepseek_v4_mega_moe.py`, `tests/parser/engine/trace_builder.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #56214 - [Model] Support DeepSeek-V4.1-Flash

- Link: https://github.com/vllm-project/vllm/pull/56214
- Status/date: merged / 2026-09-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v4_mega_moe.py`, `tests/v1/attention/test_indexer_deepseek_v4_slot_mapping.py`; associated commits `e77daef89e18`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 49 files, +3996/-138, 4994 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_deepseek_v4_mega_moe.py` modified +211/-4 (215 lines); hunks: -18,14 +18,147; -169,15 +302,79 @@ def test_deepseek_v4_mega_moe_weight_loader_uses_ep_expert...; symbols: v41_moe_config, test_deepseek_v41_moe_routes_without_hash_table, check_routing, test_deepseek_v41_fused_moe_uses_draft_counts_or_main_defaults, touching `v41_moe_config, test_deepseek_v41_moe_routes_without_hash_table, check_routing`; `tests/v1/attention/test_indexer_deepseek_v4_slot_mapping.py` modified +43/-1 (44 lines); hunks: -7,19 +7,61; symbols: test_indexer_shares_uncompressed_block_size_with_deepseek_v4_mla, test_indexer_preserves_deepseek_v41_mla_block_size, test_indexer_warmup_normalizes_zero_compress_ratios, touching `test_indexer_shares_uncompressed_block_size_with_deepseek_v4_mla, test_indexer_preserves_deepseek_v41_mla_block_size, test_indexer_warmup_normalizes_zero_compress_ratios`; `vllm/model_executor/layers/quantization/utils/fp8_utils.py` modified +9/-17 (26 lines); hunks: -937,14 +937,13 @@ def w8a8_triton_block_scaled_mm(; -1089,8 +1088,6 @@ def deepgemm_post_process_weight_scale_block(; symbols: w8a8_triton_block_scaled_mm, deepgemm_post_process_weight_scale_block, deepgemm_post_process_fp8_weight_block, touching `w8a8_triton_block_scaled_mm, deepgemm_post_process_weight_scale_block, deepgemm_post_process_fp8_weight_block`; `vllm/model_executor/layers/quantization/__init__.py` modified +15/-2 (17 lines); hunks: -115,7 +115,20 @@ def get_quantization_config(quantization: str) -> type[Quan...; -161,7 +174,7 @@ def get_quantization_config(quantization: str) -> type[Quant...; symbols: get_quantization_config, is, touching `get_quantization_config, is`.
- Code diff details:
  - `tests/models/test_deepseek_v4_mega_moe.py` modified +211/-4 (215 lines); hunks: -18,14 +18,147; -169,15 +302,79 @@ def test_deepseek_v4_mega_moe_weight_loader_uses_ep_expert...; symbols: v41_moe_config, test_deepseek_v41_moe_routes_without_hash_table, check_routing, test_deepseek_v41_fused_moe_uses_draft_counts_or_main_defaults
  - `tests/v1/attention/test_indexer_deepseek_v4_slot_mapping.py` modified +43/-1 (44 lines); hunks: -7,19 +7,61; symbols: test_indexer_shares_uncompressed_block_size_with_deepseek_v4_mla, test_indexer_preserves_deepseek_v41_mla_block_size, test_indexer_warmup_normalizes_zero_compress_ratios
  - `vllm/model_executor/layers/quantization/utils/fp8_utils.py` modified +9/-17 (26 lines); hunks: -937,14 +937,13 @@ def w8a8_triton_block_scaled_mm(; -1089,8 +1088,6 @@ def deepgemm_post_process_weight_scale_block(; symbols: w8a8_triton_block_scaled_mm, deepgemm_post_process_weight_scale_block, deepgemm_post_process_fp8_weight_block
  - `vllm/model_executor/layers/quantization/__init__.py` modified +15/-2 (17 lines); hunks: -115,7 +115,20 @@ def get_quantization_config(quantization: str) -> type[Quan...; -161,7 +174,7 @@ def get_quantization_config(quantization: str) -> type[Quant...; symbols: get_quantization_config, is
  - `vllm/model_executor/layers/fusion/quant_activation.py` modified +11/-1 (12 lines); hunks: -8,7 +8,7; -34,6 +34,16 @@ class QuantizedActivation:; symbols: QuantizedActivation, weak_ref, expose_input_quant_key
- Key code excerpts:

```diff
diff -- tests/models/test_deepseek_v4_mega_moe.py
@@ -18,14 +18,147 @@
+from vllm.models.deepseek_v4_1.common.mm_preprocess import (
+    IMAGE_PAD_ID,
+    IMAGE_SENTINEL_BASE_ID,
+)
+from vllm.models.deepseek_v4_1.nvidia.model import DeepseekV4MoE as DeepseekV41MoE
+from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config
diff -- tests/v1/attention/test_indexer_deepseek_v4_slot_mapping.py
@@ -7,19 +7,61 @@
+from vllm.models.deepseek_v4.sparse_mla import DeepseekV4SparseMLABackend
+from vllm.models.deepseek_v4_1.sparse_mla import (
+    DeepseekV4SparseMLABackend as DeepseekV41SparseMLABackend,
+)
+    DeepseekV4IndexerBackend,
+    DeepseekV41IndexerBackend,
diff -- vllm/model_executor/layers/quantization/utils/fp8_utils.py
@@ -937,14 +937,13 @@ def w8a8_triton_block_scaled_mm(
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_deepseek_v4_mega_moe.py` modified +211/-4; `tests/v1/attention/test_indexer_deepseek_v4_slot_mapping.py` modified +43/-1
  - runtime: `vllm/model_executor/layers/quantization/utils/fp8_utils.py` modified +9/-17; `vllm/model_executor/layers/quantization/__init__.py` modified +15/-2; `vllm/model_executor/layers/fusion/quant_activation.py` modified +11/-1; `vllm/model_executor/layers/quantization/utils/mxfp8_utils.py` modified +8/-2; `vllm/model_executor/models/registry.py` modified +8/-0; `vllm/model_executor/warmup/flashinfer_sparse_mla_warmup.py` modified +6/-1
- Risk and verification: The diff ships test coverage in `tests/fusion/test_quant_activation_contract.py`, `tests/kernels/attention/test_rocm_triton_attn_dsv4.py`, `tests/kernels/core/test_fused_q_kv_rmsnorm.py`, `tests/kernels/quantization/test_rocm_mxfp8_linear.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #56554 - [DSV4.1] Remove compressor-aware image sentinel token padding

- Link: https://github.com/vllm-project/vllm/pull/56554
- Status/date: merged / 2026-09-12
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/transformers_utils/configs/deepseek_v41.py`; associated commits `30118ba27d1d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +10/-132, 245 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/transformers_utils/configs/deepseek_v41.py` modified +0/-6 (6 lines); hunks: -68,9 +68,3 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/transformers_utils/configs/deepseek_v41.py` modified +0/-6 (6 lines); hunks: -68,9 +68,3 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/transformers_utils/configs/deepseek_v41.py
@@ -68,9 +68,3 @@ def __init__(
-        # The visibility span covers the image block [IMAGE_START,
-        # IMAGE_END]; the mm placeholder additionally carries a leading
-        # compressor-alignment pad of ``COMPRESS_PAD_TO - 1 - offset %
-        # COMPRESS_PAD_TO`` tokens (see common/mm_preprocess.py), with
-        # COMPRESS_PAD_TO = 2 for v4.1's ratio-2 compressors.
-        self.mm_prefix_span_leading_pad_modulus = 2 if vision_n_layers > 0 else 0
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/transformers_utils/configs/deepseek_v41.py` modified +0/-6
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v4_1/amd/vl_model.py`, `vllm/models/deepseek_v4_1/common/mm_preprocess.py`, `vllm/models/deepseek_v4_1/nvidia/vl_model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #56562 - [Perf] Fuse DSV4.1 input metadata preparation with Triton

- Link: https://github.com/vllm-project/vllm/pull/56562
- Status/date: merged / 2026-09-12
- Trace source: `git log --name-only -- <model-files>` found it through `tests/v1/attention/test_indexer_deepseek_v4_slot_mapping.py`; associated commits `13e221f83084`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +274/-63, 383 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/v1/attention/test_indexer_deepseek_v4_slot_mapping.py` modified +105/-0 (105 lines); hunks: -32,6 +32,111; symbols: test_fused_indexer_decode_metadata, test_device_token_request_mapping, test_indexer_shares_uncompressed_block_size_with_deepseek_v4_mla, touching `test_fused_indexer_decode_metadata, test_device_token_request_mapping, test_indexer_shares_uncompressed_block_size_with_deepseek_v4_mla`; `vllm/v1/attention/backends/mla/indexer.py` modified +69/-52 (121 lines); hunks: -960,28 +960,6 @@ def _prepare_global_decode_seq_lens(; -1156,12 +1134,15 @@ def build(; symbols: _prepare_global_decode_seq_lens, _build_varlen_decode_indices, _split_indexer_prefill_chunks, build, touching `_prepare_global_decode_seq_lens, _build_varlen_decode_indices, _split_indexer_prefill_chunks`; `vllm/v1/attention/ops/metadata.py` added +87/-0 (87 lines); hunks: -0,0 +1,87; symbols: _token_request, _token_request_mapping_kernel, _indexer_decode_metadata_kernel, touching `_token_request, _token_request_mapping_kernel, _indexer_decode_metadata_kernel`; `vllm/v1/attention/backend.py` modified +13/-11 (24 lines); hunks: -483,19 +483,21 @@ def token_to_req_indices(self, buffer: torch.Tensor) -> to...; symbols: token_to_req_indices, touching `token_to_req_indices`.
- Code diff details:
  - `tests/v1/attention/test_indexer_deepseek_v4_slot_mapping.py` modified +105/-0 (105 lines); hunks: -32,6 +32,111; symbols: test_fused_indexer_decode_metadata, test_device_token_request_mapping, test_indexer_shares_uncompressed_block_size_with_deepseek_v4_mla
  - `vllm/v1/attention/backends/mla/indexer.py` modified +69/-52 (121 lines); hunks: -960,28 +960,6 @@ def _prepare_global_decode_seq_lens(; -1156,12 +1134,15 @@ def build(; symbols: _prepare_global_decode_seq_lens, _build_varlen_decode_indices, _split_indexer_prefill_chunks, build
  - `vllm/v1/attention/ops/metadata.py` added +87/-0 (87 lines); hunks: -0,0 +1,87; symbols: _token_request, _token_request_mapping_kernel, _indexer_decode_metadata_kernel
  - `vllm/v1/attention/backend.py` modified +13/-11 (24 lines); hunks: -483,19 +483,21 @@ def token_to_req_indices(self, buffer: torch.Tensor) -> to...; symbols: token_to_req_indices
- Key code excerpts:

```diff
diff -- tests/v1/attention/test_indexer_deepseek_v4_slot_mapping.py
@@ -32,6 +32,111 @@
+@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
+@pytest.mark.parametrize("query_lens", [[1], [6] * 16, [0, 2, 6, 0, 4], [0, 0, 0]])
+@pytest.mark.parametrize("padding", [0, 17])
+def test_fused_indexer_decode_metadata(query_lens, padding):
+    """Flatten device query boundaries and clear graph padding on every replay."""
+    from vllm.v1.attention.ops.metadata import _indexer_decode_metadata_kernel
diff -- vllm/v1/attention/backends/mla/indexer.py
@@ -960,28 +960,6 @@ def _prepare_global_decode_seq_lens(
-    def _build_varlen_decode_indices(
-        self,
-        decode_lens: torch.Tensor,
-        decode_lens_cpu: torch.Tensor,
-        num_decode_tokens: int,
-    ) -> torch.Tensor:
diff -- vllm/v1/attention/ops/metadata.py
@@ -0,0 +1,87 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/v1/attention/test_indexer_deepseek_v4_slot_mapping.py` modified +105/-0
  - runtime: `vllm/v1/attention/backends/mla/indexer.py` modified +69/-52; `vllm/v1/attention/ops/metadata.py` added +87/-0; `vllm/v1/attention/backend.py` modified +13/-11
- Risk and verification: The diff ships test coverage in `tests/v1/attention/test_indexer_deepseek_v4_slot_mapping.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #56599 - [CI] Update DeepSeek V4.1 MegaMoE routing test

- Link: https://github.com/vllm-project/vllm/pull/56599
- Status/date: merged / 2026-09-12
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v4_mega_moe.py`; associated commits `1ee4be4dbc57`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +3/-6, 30 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_deepseek_v4_mega_moe.py` modified +3/-6 (9 lines); hunks: -18,10 +18,7; -78,7 +75,7 @@ def test_deepseek_v41_moe_routes_without_hash_table(; symbols: test_deepseek_v41_moe_routes_without_hash_table, touching `test_deepseek_v41_moe_routes_without_hash_table`.
- Code diff details:
  - `tests/models/test_deepseek_v4_mega_moe.py` modified +3/-6 (9 lines); hunks: -18,10 +18,7; -78,7 +75,7 @@ def test_deepseek_v41_moe_routes_without_hash_table(; symbols: test_deepseek_v41_moe_routes_without_hash_table
- Key code excerpts:

```diff
diff -- tests/models/test_deepseek_v4_mega_moe.py
@@ -18,10 +18,7 @@
-from vllm.models.deepseek_v4_1.common.mm_preprocess import (
-    IMAGE_PAD_ID,
-    IMAGE_SENTINEL_BASE_ID,
-)
+from vllm.models.deepseek_v4_1.common.mm_preprocess import IMAGE_SENTINEL_BASE_ID
@@ -78,7 +75,7 @@ def test_deepseek_v41_moe_routes_without_hash_table(
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_deepseek_v4_mega_moe.py` modified +3/-6
- Risk and verification: The diff ships test coverage in `tests/models/test_deepseek_v4_mega_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #56299 - [Bugfix][Frontend] Support Responses text types in DeepSeek V4.1

- Link: https://github.com/vllm-project/vllm/pull/56299
- Status/date: merged / 2026-09-14
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tokenizers_/test_deepseek_v41.py`, `vllm/tokenizers/deepseek_v41.py`; associated commits `eb42686a30cd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +19/-1, 34 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tokenizers_/test_deepseek_v41.py` modified +18/-0 (18 lines); hunks: -99,6 +99,24 @@ def test_raw_text_parts_preserve_reference_separator():; symbols: test_raw_text_parts_preserve_reference_separator, test_responses_text_parts_match_chat_text_parts, test_mid_system_gets_its_own_marker_and_generation_header, touching `test_raw_text_parts_preserve_reference_separator, test_responses_text_parts_match_chat_text_parts, test_mid_system_gets_its_own_marker_and_generation_header`; `vllm/tokenizers/deepseek_v41.py` modified +1/-1 (2 lines); hunks: -32,7 +32,7 @@ def _normalize_messages(; symbols: _normalize_messages, touching `_normalize_messages`.
- Code diff details:
  - `tests/tokenizers_/test_deepseek_v41.py` modified +18/-0 (18 lines); hunks: -99,6 +99,24 @@ def test_raw_text_parts_preserve_reference_separator():; symbols: test_raw_text_parts_preserve_reference_separator, test_responses_text_parts_match_chat_text_parts, test_mid_system_gets_its_own_marker_and_generation_header
  - `vllm/tokenizers/deepseek_v41.py` modified +1/-1 (2 lines); hunks: -32,7 +32,7 @@ def _normalize_messages(; symbols: _normalize_messages
- Key code excerpts:

```diff
diff -- tests/tokenizers_/test_deepseek_v41.py
@@ -99,6 +99,24 @@ def test_raw_text_parts_preserve_reference_separator():
+@pytest.mark.parametrize(
+    ("role", "responses_type"),
+    [("user", "input_text"), ("assistant", "output_text")],
+)
+def test_responses_text_parts_match_chat_text_parts(role, responses_type):
+    responses_message = {
diff -- vllm/tokenizers/deepseek_v41.py
@@ -32,7 +32,7 @@ def _normalize_messages(
-                if part_type == "text":
+                if part_type in ("text", "input_text", "output_text"):
```

- Extracted files (not manually reviewed):
  - tests: `tests/tokenizers_/test_deepseek_v41.py` modified +18/-0
  - runtime: `vllm/tokenizers/deepseek_v41.py` modified +1/-1
- Risk and verification: The diff ships test coverage in `tests/tokenizers_/test_deepseek_v41.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #56513 - [ROCm][DSV4.1][Perf] Fold the mHC post step into the delayed pre projection

- Link: https://github.com/vllm-project/vllm/pull/56513
- Status/date: merged / 2026-09-14
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/amd/model.py`; associated commits `00972dfd7298`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +346/-64, 633 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/model.py` modified +37/-17 (54 lines); hunks: -274,7 +274,7 @@ def forward(; -288,7 +288,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/model.py` modified +37/-17 (54 lines); hunks: -274,7 +274,7 @@ def forward(; -288,7 +288,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/model.py
@@ -274,7 +274,7 @@ def forward(
-                post_mix, res_mix, x, attn_pre = self.mhc_pre_delayed(
+                residual, post_mix, res_mix, x, attn_pre = self.mhc_pre_delayed(
@@ -288,7 +288,7 @@ def forward(
-                post_mix, res_mix, x, attn_pre = self.mhc_pre_delayed(
+                residual, post_mix, res_mix, x, attn_pre = self.mhc_pre_delayed(
@@ -301,18 +301,7 @@ def forward(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/model.py` modified +37/-17
- Risk and verification: The diff ships test coverage in `tests/kernels/test_mhc_kernels.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #56633 - [Perf][DSv4.1] Fold the mHC post block into the delayed pre projection

- Link: https://github.com/vllm-project/vllm/pull/56633
- Status/date: merged / 2026-09-14
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/nvidia/dspark.py`, `vllm/models/deepseek_v41/nvidia/model.py`; associated commits `5372e72a9884`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +837/-92, 1316 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/model.py` modified +126/-52 (178 lines); hunks: -20,6 +20,7; -214,17 +215,45 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`; `vllm/models/deepseek_v41/nvidia/dspark.py` modified +1/-1 (2 lines); hunks: -207,7 +207,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +126/-52 (178 lines); hunks: -20,6 +20,7; -214,17 +215,45 @@ def __init__(; symbols: __init__, forward
  - `vllm/models/deepseek_v41/nvidia/dspark.py` modified +1/-1 (2 lines); hunks: -207,7 +207,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/model.py
@@ -20,6 +20,7 @@
+    mhc_fused_post_pre_delayed_tilelang,
@@ -214,17 +215,45 @@ def __init__(
+            from vllm.model_executor.kernels.mhc.tilelang_kernels import (
+                mhc_fused_post_pre_splits,
+            )
-            for input_size, use_pre_mix in (
diff -- vllm/models/deepseek_v41/nvidia/dspark.py
@@ -207,7 +207,7 @@ def forward(
-            hidden_states, residual, post_mix, res_mix, pre_mix = layer(
+            hidden_states, residual, post_mix, res_mix, pre_mix, _ = layer(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/model.py` modified +126/-52; `vllm/models/deepseek_v41/nvidia/dspark.py` modified +1/-1
- Risk and verification: The diff ships test coverage in `tests/distributed/test_engram_dp_shard.py`, `tests/kernels/test_mhc_jit_warmup.py`, `tests/kernels/test_mhc_kernels.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #56741 - [Refactor] Normalize DeepSeek V4.1 model package naming

- Link: https://github.com/vllm-project/vllm/pull/56741
- Status/date: merged / 2026-09-14
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v4_mega_moe.py`, `tests/v1/attention/test_indexer_deepseek_v4_slot_mapping.py`, `vllm/models/deepseek_v41/__init__.py`, `vllm/models/deepseek_v41/amd/__init__.py`, `vllm/models/deepseek_v41/amd/dspark.py` and 29 files; associated commits `cf1584f373d0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 44 files, +71/-72, 476 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/attention.py` renamed +7/-7 (14 lines); hunks: -26,7 +26,7; -49,8 +49,8; symbols: DeepseekV4Attention, __init__, forward, _can_fuse_query_quant, touching `DeepseekV4Attention, __init__, forward`; `vllm/models/deepseek_v41/amd/rocm.py` renamed +3/-3 (6 lines); hunks: -13,9 +13,9; `vllm/models/deepseek_v41/nvidia/engram.py` renamed +3/-3 (6 lines); hunks: -23,16 +23,16; `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` renamed +3/-3 (6 lines); hunks: -13,12 +13,12.
- Code diff details:
  - `vllm/models/deepseek_v41/attention.py` renamed +7/-7 (14 lines); hunks: -26,7 +26,7; -49,8 +49,8; symbols: DeepseekV4Attention, __init__, forward, _can_fuse_query_quant
  - `vllm/models/deepseek_v41/amd/rocm.py` renamed +3/-3 (6 lines); hunks: -13,9 +13,9
  - `vllm/models/deepseek_v41/nvidia/engram.py` renamed +3/-3 (6 lines); hunks: -23,16 +23,16
  - `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` renamed +3/-3 (6 lines); hunks: -13,12 +13,12
  - `vllm/models/deepseek_v41/nvidia/flashmla.py` renamed +3/-3 (6 lines); hunks: -10,13 +10,13
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/attention.py
@@ -26,7 +26,7 @@
-from vllm.models.deepseek_v4_1.common.ops import (
+from vllm.models.deepseek_v41.common.ops import (
@@ -49,8 +49,8 @@
-from vllm.models.deepseek_v4_1.common.rope import build_deepseek_v4_rope
-from vllm.models.deepseek_v4_1.compressor import DeepseekCompressor
+from vllm.models.deepseek_v41.common.rope import build_deepseek_v4_rope
diff -- vllm/models/deepseek_v41/amd/rocm.py
@@ -13,9 +13,9 @@
-from vllm.models.deepseek_v4_1.attention import DeepseekV4Attention
-from vllm.models.deepseek_v4_1.common.ops import dequantize_and_gather_k_cache
-from vllm.models.deepseek_v4_1.sparse_mla import (
+from vllm.models.deepseek_v41.attention import DeepseekV4Attention
+from vllm.models.deepseek_v41.common.ops import dequantize_and_gather_k_cache
+from vllm.models.deepseek_v41.sparse_mla import (
diff -- vllm/models/deepseek_v41/nvidia/engram.py
@@ -23,16 +23,16 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/attention.py` renamed +7/-7; `vllm/models/deepseek_v41/amd/rocm.py` renamed +3/-3; `vllm/models/deepseek_v41/nvidia/engram.py` renamed +3/-3; `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` renamed +3/-3; `vllm/models/deepseek_v41/nvidia/flashmla.py` renamed +3/-3; `vllm/models/deepseek_v41/nvidia/model.py` renamed +3/-3
  - tests: `tests/models/test_deepseek_v4_mega_moe.py` modified +2/-2
- Risk and verification: The diff ships test coverage in `tests/distributed/test_engram_dp_shard.py`, `tests/kernels/core/test_fused_q_kv_rmsnorm.py`, `tests/kernels/test_compressor_kv_cache.py`, `tests/kernels/test_engram.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #56366 - [Bugfix][Rust Frontend][Multimodal] Align DeepSeek V4.1 and Kimi K3 media with rendered placeholders

- Link: https://github.com/vllm-project/vllm/pull/56366
- Status/date: merged / 2026-09-14
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/chat/src/renderer/deepseek_v4/mod.rs`, `rust/src/chat/src/renderer/deepseek_v41/mod.rs`, `rust/src/chat/src/renderer/deepseek_v41/tests.rs`; associated commits `7b1ea3f52444`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 18 files, +415/-85, 900 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/chat/src/renderer/deepseek_v41/tests.rs` modified +77/-1 (78 lines); hunks: -8,7 +8,7 @@ use serde_json::{Value, json};; -83,6 +83,82 @@ fn inlines_image_placeholder_at_image_part_positions() {; `rust/src/chat/src/renderer/kimi_k3/tests.rs` modified +59/-0 (59 lines); hunks: -284,6 +284,65 @@ fn partial_tool_results_keep_assistant_call_position() {; `rust/src/chat/src/renderer/mod.rs` modified +13/-0 (13 lines); hunks: -30,11 +30,24 @@ pub use inkling::InklingChatRenderer;; `rust/src/chat/src/renderer/deepseek_v41/mod.rs` modified +4/-1 (5 lines); hunks: -21,9 +21,12 @@ impl DeepSeekV41ChatRenderer {.
- Code diff details:
  - `rust/src/chat/src/renderer/deepseek_v41/tests.rs` modified +77/-1 (78 lines); hunks: -8,7 +8,7 @@ use serde_json::{Value, json};; -83,6 +83,82 @@ fn inlines_image_placeholder_at_image_part_positions() {
  - `rust/src/chat/src/renderer/kimi_k3/tests.rs` modified +59/-0 (59 lines); hunks: -284,6 +284,65 @@ fn partial_tool_results_keep_assistant_call_position() {
  - `rust/src/chat/src/renderer/mod.rs` modified +13/-0 (13 lines); hunks: -30,11 +30,24 @@ pub use inkling::InklingChatRenderer;
  - `rust/src/chat/src/renderer/deepseek_v41/mod.rs` modified +4/-1 (5 lines); hunks: -21,9 +21,12 @@ impl DeepSeekV41ChatRenderer {
  - `rust/src/chat/src/renderer/kimi_k3/mod.rs` modified +4/-1 (5 lines); hunks: -30,9 +30,12 @@ impl KimiK3ChatRenderer {
- Key code excerpts:

```diff
diff -- rust/src/chat/src/renderer/deepseek_v41/tests.rs
@@ -8,7 +8,7 @@ use serde_json::{Value, json};
-use crate::event::AssistantContentBlock;
+use crate::event::{AssistantContentBlock, AssistantToolCall};
@@ -83,6 +83,82 @@ fn inlines_image_placeholder_at_image_part_positions() {
+#[test]
+fn media_order_follows_reordered_tool_results() {
+    let renderer = DeepSeekV41ChatRenderer::new();
diff -- rust/src/chat/src/renderer/kimi_k3/tests.rs
@@ -284,6 +284,65 @@ fn partial_tool_results_keep_assistant_call_position() {
+#[test]
+fn media_order_follows_reordered_tool_results() {
+    let mut request = crate::request::ChatRequest::for_test();
+    request.messages = vec![
+        ChatMessage::assistant_blocks(vec![
+            AssistantContentBlock::ToolCall(AssistantToolCall {
diff -- rust/src/chat/src/renderer/mod.rs
@@ -30,11 +30,24 @@ pub use inkling::InklingChatRenderer;
```

- Extracted files (not manually reviewed):
  - other: `rust/src/chat/src/renderer/deepseek_v41/tests.rs` modified +77/-1; `rust/src/chat/src/renderer/kimi_k3/tests.rs` modified +59/-0; `rust/src/chat/src/renderer/mod.rs` modified +13/-0; `rust/src/chat/src/renderer/deepseek_v41/mod.rs` modified +4/-1; `rust/src/chat/src/renderer/kimi_k3/mod.rs` modified +4/-1; `rust/src/chat/src/renderer/deepseek_v32/mod.rs` modified +1/-0
- Risk and verification: No explicit test appears among the selected files; future edits should add or run model loading, short generation, and parser/multimodal regression checks.

### PR #56254 - [DSA] Wire DeepGEMM sparse MQA logits into the DeepSeek V4.1 indexer

- Link: https://github.com/vllm-project/vllm/pull/56254
- Status/date: merged / 2026-09-15
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v4/common/ops/fused_indexer_q.py`, `vllm/models/deepseek_v4/nvidia/ops/fused_indexer_q_cutedsl.py`, `vllm/models/deepseek_v41/attention.py`; associated commits `12575123059c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +1830/-26, 2149 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/attention.py` modified +67/-20 (87 lines); hunks: -4,6 +4,7; -25,6 +26,7; symbols: __init__, get_kv_cache_spec, forward, get_attn_backend, touching `__init__, get_kv_cache_spec, forward`; `vllm/models/deepseek_v4/common/ops/fused_indexer_q.py` modified +22/-2 (24 lines); hunks: -309,12 +309,22 @@ def __call__(; -434,12 +444,14 @@ def dispatch( # type: ignore[override]; symbols: __call__, _indexer_weights_out_dtypes, FusedIndexerQRopeMxFp4TritonKernel, CompileKey, touching `__call__, _indexer_weights_out_dtypes, FusedIndexerQRopeMxFp4TritonKernel`; `vllm/models/deepseek_v4/nvidia/ops/fused_indexer_q_cutedsl.py` modified +15/-2 (17 lines); hunks: -165,6 +165,7 @@ class CompileKey:; -177,6 +178,7 @@ def kernel(compile_key: CompileKey) -> Any:; symbols: CompileKey, kernel, device_kernel, host_entrypoint, touching `CompileKey, kernel, device_kernel`; `vllm/config/attention.py` modified +9/-0 (9 lines); hunks: -86,6 +86,15 @@ class AttentionConfig:; symbols: AttentionConfig, GPU, touching `AttentionConfig, GPU`.
- Code diff details:
  - `vllm/models/deepseek_v41/attention.py` modified +67/-20 (87 lines); hunks: -4,6 +4,7; -25,6 +26,7; symbols: __init__, get_kv_cache_spec, forward, get_attn_backend
  - `vllm/models/deepseek_v4/common/ops/fused_indexer_q.py` modified +22/-2 (24 lines); hunks: -309,12 +309,22 @@ def __call__(; -434,12 +444,14 @@ def dispatch( # type: ignore[override]; symbols: __call__, _indexer_weights_out_dtypes, FusedIndexerQRopeMxFp4TritonKernel, CompileKey
  - `vllm/models/deepseek_v4/nvidia/ops/fused_indexer_q_cutedsl.py` modified +15/-2 (17 lines); hunks: -165,6 +165,7 @@ class CompileKey:; -177,6 +178,7 @@ def kernel(compile_key: CompileKey) -> Any:; symbols: CompileKey, kernel, device_kernel, host_entrypoint
  - `vllm/config/attention.py` modified +9/-0 (9 lines); hunks: -86,6 +86,15 @@ class AttentionConfig:; symbols: AttentionConfig, GPU
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/attention.py
@@ -4,6 +4,7 @@
+import math
@@ -25,6 +26,7 @@
+from vllm.model_executor.layers.sparse_mqa_indexer import SparseMQAIndexer
@@ -63,6 +65,9 @@
+from vllm.v1.attention.backends.mla.sparse_indexer import (
+    DeepseekV41SparseIndexerBackend,
diff -- vllm/models/deepseek_v4/common/ops/fused_indexer_q.py
@@ -309,12 +309,22 @@ def __call__(
+def _indexer_weights_out_dtypes(vllm_config: Any) -> tuple[torch.dtype, ...]:
+    """Weights dtypes the model's indexer layers ask for: fp32 for the dense
+    scoring kernels, plus bf16 when the DeepSeek V4.1 sparse-logits indexer
+    (`SparseMQAIndexer`) is enabled."""
+    if vllm_config.attention_config.indexer_sparse_logits:
+        return (torch.float32, torch.bfloat16)
diff -- vllm/models/deepseek_v4/nvidia/ops/fused_indexer_q_cutedsl.py
@@ -165,6 +165,7 @@ class CompileKey:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/attention.py` modified +67/-20; `vllm/models/deepseek_v4/common/ops/fused_indexer_q.py` modified +22/-2; `vllm/models/deepseek_v4/nvidia/ops/fused_indexer_q_cutedsl.py` modified +15/-2; `vllm/config/attention.py` modified +9/-0
- Risk and verification: The diff ships test coverage in `tests/kernels/test_fused_indexer_q_rope_quant.py`, `tests/model_executor/layers/test_mla_short_prefill_indexer.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #56893 - [Model][DSv4.1] Store the whole KV in MXFP8 (FlashMLA V4.1 record)

- Link: https://github.com/vllm-project/vllm/pull/56893
- Status/date: merged / 2026-09-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/kernels/test_fused_deepseek_v4_qnorm_rope_kv_insert.py`, `vllm/models/deepseek_v4/nvidia/ops/dequant_gather_k_cutedsl.py`, `vllm/models/deepseek_v41/amd/dspark.py`, `vllm/models/deepseek_v41/attention.py`, `vllm/models/deepseek_v41/common/ops/cache_utils.py` and 7 files; associated commits `e6eb0d120c48`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +709/-110, 1334 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +186/-8 (194 lines); hunks: -36,6 +36,18; -163,23 +175,81 @@ def quantize_and_insert_k_kernel(; symbols: quantize_and_insert_k_kernel, _quantize_and_insert_k_mxfp8_kernel, quantize_and_insert_k_cache, touching `quantize_and_insert_k_kernel, _quantize_and_insert_k_mxfp8_kernel, quantize_and_insert_k_cache`; `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py` modified +70/-6 (76 lines); hunks: -232,10 +232,13 @@ def rope_quant_insert(; -246,8 +249,15 @@ def rope_quant_insert(; symbols: rope_quant_insert, _rope_quant_insert_kernel, _rope_quant_insert_mxfp8_kernel, _rope_plain_insert_kernel, touching `rope_quant_insert, _rope_quant_insert_kernel, _rope_quant_insert_mxfp8_kernel`; `vllm/models/deepseek_v4/nvidia/ops/dequant_gather_k_cutedsl.py` modified +39/-23 (62 lines); hunks: -23,10 +23,11; -35,17 +36,20 @@ class DequantGatherKCacheKernel(; symbols: DequantGatherKCacheKernel, CompileKey, kernel, load_g2s, touching `DequantGatherKCacheKernel, CompileKey, kernel`; `vllm/models/deepseek_v41/attention.py` modified +34/-9 (43 lines); hunks: -51,6 +51,7; -109,6 +110,16 @@ def _fill_short_context_topk_indices(; symbols: _fill_short_context_topk_indices, _use_v41_mxfp8_kv_record, _resolve_dsv4_kv_cache_dtype, __init__, touching `_fill_short_context_topk_indices, _use_v41_mxfp8_kv_record, _resolve_dsv4_kv_cache_dtype`.
- Code diff details:
  - `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +186/-8 (194 lines); hunks: -36,6 +36,18; -163,23 +175,81 @@ def quantize_and_insert_k_kernel(; symbols: quantize_and_insert_k_kernel, _quantize_and_insert_k_mxfp8_kernel, quantize_and_insert_k_cache
  - `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py` modified +70/-6 (76 lines); hunks: -232,10 +232,13 @@ def rope_quant_insert(; -246,8 +249,15 @@ def rope_quant_insert(; symbols: rope_quant_insert, _rope_quant_insert_kernel, _rope_quant_insert_mxfp8_kernel, _rope_plain_insert_kernel
  - `vllm/models/deepseek_v4/nvidia/ops/dequant_gather_k_cutedsl.py` modified +39/-23 (62 lines); hunks: -23,10 +23,11; -35,17 +36,20 @@ class DequantGatherKCacheKernel(; symbols: DequantGatherKCacheKernel, CompileKey, kernel, load_g2s
  - `vllm/models/deepseek_v41/attention.py` modified +34/-9 (43 lines); hunks: -51,6 +51,7; -109,6 +110,16 @@ def _fill_short_context_topk_indices(; symbols: _fill_short_context_topk_indices, _use_v41_mxfp8_kv_record, _resolve_dsv4_kv_cache_dtype, __init__
  - `vllm/models/deepseek_v41/amd/dspark.py` modified +2/-0 (2 lines); hunks: -259,6 +259,8 @@ def _insert_context_kv(; symbols: _insert_context_kv
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/common/ops/cache_utils.py
@@ -36,6 +36,18 @@
+# Per-token byte width of the two paged fp8 records. Both put a page's whole
+# data region ahead of its whole scale region, so ``k_cache.shape[-1]`` -- the
+# width the KV-cache spec publishes -- identifies the record:
+#   V4   (584 B): 448 fp8 e4m3 NoPE + 64 bf16 RoPE, then 7 UE8M0 scales of 64
+#                 dims each plus a pad byte.
+#   V4.1 (528 B): all 512 dims as fp8 e4m3 (RoPE included), then 16 UE8M0
diff -- vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py
@@ -232,10 +232,13 @@ def rope_quant_insert(
-    layout: ``uint8`` is the fp8_ds_mla paged layout (576 value bytes and eight
-    segregated UE8M0 scale bytes per token, including one zero padding scale);
-    ``bfloat16`` and ``float8_e4m3fn`` are the plain [448 NoPE | 64 RoPE] rows
-    read by FlashInfer, the latter scaled by the per-tensor ``fp8_scale``.
+    layout: ``uint8`` is the fp8_ds_mla paged layout, whose record the
+    per-token byte width names -- 584 B for V4 (576 value bytes and eight
diff -- vllm/models/deepseek_v4/nvidia/ops/dequant_gather_k_cutedsl.py
@@ -23,10 +23,11 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +186/-8; `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py` modified +70/-6; `vllm/models/deepseek_v4/nvidia/ops/dequant_gather_k_cutedsl.py` modified +39/-23; `vllm/models/deepseek_v41/attention.py` modified +34/-9; `vllm/models/deepseek_v41/amd/dspark.py` modified +2/-0; `vllm/models/deepseek_v41/nvidia/dspark.py` modified +2/-0
  - tests: `tests/kernels/test_fused_deepseek_v4_qnorm_rope_kv_insert.py` modified +98/-0
- Risk and verification: The diff ships test coverage in `tests/kernels/test_compressor_kv_cache.py`, `tests/kernels/test_fused_deepseek_v4_qnorm_rope_kv_insert.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #56903 - [Perf][DSpark] Collapse DeepSeek-V4.1 draft states before SP all-gather

- Link: https://github.com/vllm-project/vllm/pull/56903
- Status/date: merged / 2026-09-15
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/nvidia/dspark.py`; associated commits `073f883b56a5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +23/-3, 46 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/dspark.py` modified +2/-3 (5 lines); hunks: -217,15 +217,14 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/dspark.py` modified +2/-3 (5 lines); hunks: -217,15 +217,14 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/dspark.py
@@ -217,15 +217,14 @@ def forward(
-        if self.use_sequence_parallel:
-            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
-            pre_mix = sp_all_gather(pre_mix)[:full_num_tokens]
+        if self.use_sequence_parallel:
+            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/dspark.py` modified +2/-3
- Risk and verification: The diff ships test coverage in `tests/kernels/test_mhc_kernels.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #56962 - [Perf][Kernel] Integrate Mega-mHC from DeepGEMM for DeepSeek V4.1 (reopen of #56255)

- Link: https://github.com/vllm-project/vllm/pull/56962
- Status/date: merged / 2026-09-15
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/nvidia/model.py`, `vllm/models/deepseek_v41/nvidia/ops/__init__.py`, `vllm/models/deepseek_v41/nvidia/ops/mega_mhc.py`; associated commits `bb5507741155`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +316/-41, 471 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/ops/mega_mhc.py` added +156/-0 (156 lines); hunks: -0,0 +1,156; symbols: is_mega_mhc_supported, mhc_shifted_post_pre_deep_gemm, mhc_shifted_post_pre, touching `is_mega_mhc_supported, mhc_shifted_post_pre_deep_gemm, mhc_shifted_post_pre`; `vllm/models/deepseek_v41/nvidia/model.py` modified +34/-38 (72 lines); hunks: -20,7 +20,6; -79,6 +78,7; symbols: forward, touching `forward`; `vllm/models/deepseek_v41/nvidia/ops/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/ops/mega_mhc.py` added +156/-0 (156 lines); hunks: -0,0 +1,156; symbols: is_mega_mhc_supported, mhc_shifted_post_pre_deep_gemm, mhc_shifted_post_pre
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +34/-38 (72 lines); hunks: -20,7 +20,6; -79,6 +78,7; symbols: forward
  - `vllm/models/deepseek_v41/nvidia/ops/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/ops/mega_mhc.py
@@ -0,0 +1,156 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import functools
+import torch
+from vllm.model_executor.kernels.mhc.tilelang import (
+    mhc_fused_post_pre_delayed_tilelang,
diff -- vllm/models/deepseek_v41/nvidia/model.py
@@ -20,7 +20,6 @@
-    mhc_fused_post_pre_delayed_tilelang,
@@ -79,6 +78,7 @@
+from .ops.mega_mhc import mhc_shifted_post_pre
@@ -403,25 +403,23 @@ def forward(
-            residual, post_mix, res_mix, x, attn_pre, aux = (
-                mhc_fused_post_pre_delayed_tilelang(
diff -- vllm/models/deepseek_v41/nvidia/ops/__init__.py
@@ -0,0 +1,2 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/ops/mega_mhc.py` added +156/-0; `vllm/models/deepseek_v41/nvidia/model.py` modified +34/-38; `vllm/models/deepseek_v41/nvidia/ops/__init__.py` added +2/-0
- Risk and verification: The diff ships test coverage in `tests/kernels/quantization/test_block_fp8.py`, `tests/kernels/test_mhc_kernels.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #56593 - [Bugfix][Rust Frontend] Honor `add_generation_prompt` in DeepSeek V3.2/V4/V4.1 renderers

- Link: https://github.com/vllm-project/vllm/pull/56593
- Status/date: merged / 2026-09-15
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/chat/src/renderer/deepseek_v4/tests.rs`, `rust/src/chat/src/renderer/deepseek_v41/tests.rs`; associated commits `142020c6c2c0`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 5 files, +217/-24, 362 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/chat/src/renderer/deepseek_v4/tests.rs` modified +91/-0 (91 lines); hunks: -633,3 +633,94 @@ fn continue_final_assistant_omits_final_eos() {; `rust/src/chat/src/renderer/deepseek_v41/tests.rs` modified +46/-1 (47 lines); hunks: -10,7 +10,9 @@ use super::DeepSeekV41ChatRenderer;; -281,6 +283,49 @@ fn mid_system_advances_last_user_boundary_and_drops_old_rea...; `rust/src/chat/src/renderer/deepseek_v32/tests.rs` modified +38/-0 (38 lines); hunks: -281,6 +281,44 @@ fn assistant_after_last_user_requires_reasoning_or_tool_cal....
- Code diff details:
  - `rust/src/chat/src/renderer/deepseek_v4/tests.rs` modified +91/-0 (91 lines); hunks: -633,3 +633,94 @@ fn continue_final_assistant_omits_final_eos() {
  - `rust/src/chat/src/renderer/deepseek_v41/tests.rs` modified +46/-1 (47 lines); hunks: -10,7 +10,9 @@ use super::DeepSeekV41ChatRenderer;; -281,6 +283,49 @@ fn mid_system_advances_last_user_boundary_and_drops_old_rea...
  - `rust/src/chat/src/renderer/deepseek_v32/tests.rs` modified +38/-0 (38 lines); hunks: -281,6 +281,44 @@ fn assistant_after_last_user_requires_reasoning_or_tool_cal...
- Key code excerpts:

```diff
diff -- rust/src/chat/src/renderer/deepseek_v4/tests.rs
@@ -633,3 +633,94 @@ fn continue_final_assistant_omits_final_eos() {
+#[test]
+fn last_user_turn_appends_generation_prompt_by_default() {
+    let request = thinking_request(vec![ChatMessage::user("Hello")]);
+    let rendered = render_request(&request);
+    assert!(rendered.ends_with("<｜User｜>Hello<｜Assistant｜><think>"));
+}
diff -- rust/src/chat/src/renderer/deepseek_v41/tests.rs
@@ -10,7 +10,9 @@ use super::DeepSeekV41ChatRenderer;
-use crate::request::{ChatContent, ChatContentPart, ChatMessage, ChatRequest, ReasoningEffort};
+use crate::request::{
+    ChatContent, ChatContentPart, ChatMessage, ChatRequest, GenerationPromptMode, ReasoningEffort,
+};
@@ -281,6 +283,49 @@ fn mid_system_advances_last_user_boundary_and_drops_old_reasoning() {
+#[test]
diff -- rust/src/chat/src/renderer/deepseek_v32/tests.rs
@@ -281,6 +281,44 @@ fn assistant_after_last_user_requires_reasoning_or_tool_calls() {
```

- Extracted files (not manually reviewed):
  - other: `rust/src/chat/src/renderer/deepseek_v4/tests.rs` modified +91/-0; `rust/src/chat/src/renderer/deepseek_v41/tests.rs` modified +46/-1; `rust/src/chat/src/renderer/deepseek_v32/tests.rs` modified +38/-0
- Risk and verification: No explicit test appears among the selected files; future edits should add or run model loading, short generation, and parser/multimodal regression checks.

### PR #56255 - [DSv4.1] Integrate Mega-mHC from DeepGEMM

- Link: https://github.com/vllm-project/vllm/pull/56255
- Status/date: closed / 2026-09-15
- Trace source: preserved from an explicit existing history/skill citation
- Generated inventory (not a manual audit): GitHub files API, 11 files, +315/-43, 566 patch lines available.

- `vllm/models/deepseek_v4_1/nvidia/ops/mega_mhc.py` added +144/-0 (144 lines); hunks: -0,0 +1,144; symbols: is_mega_mhc_supported, mhc_shifted_post_pre_deep_gemm, mhc_shifted_post_pre
- `vllm/models/deepseek_v4_1/nvidia/model.py` modified +41/-21 (62 lines); hunks: -76,6 +76,7; -334,30 +335,48 @@ def forward(; symbols: forward
- `vllm/models/deepseek_v4_1/nvidia/ops/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2
- `tests/kernels/test_mhc_kernels.py` modified +88/-0 (88 lines); hunks: -9,9 +9,11; -32,6 +34,10; symbols: reference, test_mhc_pre_delayed_custom_op_supports_compile, test_deep_gemm_mega_mhc_correctness, sinkhorn_normalize_ref
- `cmake/external_projects/deepgemm.cmake` modified +14/-13 (27 lines); hunks: -29,8 +29,8 @@ if(DEEPGEMM_SRC_DIR); -51,16 +51,14 @@ else()
- `vllm/utils/deep_gemm.py` modified +14/-1 (15 lines); hunks: -159,6 +159,7 @@ def _missing(*_: Any, **__: Any) -> NoReturn:; -231,7 +232,7 @@ def _lazy_init() -> None:; symbols: _missing, _lazy_init, tf32_hc_prenorm_gemm
- `tests/kernels/quantization/test_block_fp8.py` modified +6/-1 (7 lines); hunks: -27,6 +27,7; -291,7 +292,11 @@ def test_w8a8_block_fp8_deep_gemm_matmul(M, N, K, block_siz...; symbols: test_w8a8_block_fp8_deep_gemm_matmul
- `vllm/platforms/cuda.py` modified +2/-3 (5 lines); hunks: -705,9 +705,8 @@ def support_static_graph_mode(cls) -> bool:; symbols: support_static_graph_mode, support_deep_gemm

```diff
diff -- vllm/models/deepseek_v4_1/nvidia/ops/mega_mhc.py
@@ -0,0 +1,144 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import functools
+import torch
+from vllm.model_executor.kernels.mhc.tilelang import (
+    mhc_post_tilelang,
diff -- vllm/models/deepseek_v4_1/nvidia/model.py
@@ -76,6 +76,7 @@
+from .ops.mega_mhc import mhc_shifted_post_pre
@@ -334,30 +335,48 @@ def forward(
-            residual = mhc_post_tilelang(x, residual, post_mix, res_mix)
+                residual = mhc_post_tilelang(x, residual, post_mix, res_mix)
-            post_mix, res_mix, x, attn_pre = mhc_pre_delayed_tilelang(
-                residual,
diff -- vllm/models/deepseek_v4_1/nvidia/ops/__init__.py
@@ -0,0 +1,2 @@
```

### PR #56441 - [Perf][DSpark] Add KV-only context insertion across V4.1 cache formats

- Link: https://github.com/vllm-project/vllm/pull/56441
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/nvidia/dspark.py`; associated commits `6ecd97f1b7fb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +234/-61, 345 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/dspark.py` modified +17/-60 (77 lines); hunks: -234,67 +234,24 @@ def _insert_context_kv(; symbols: _insert_context_kv, DSparkDeepseekV4ForCausalLM, touching `_insert_context_kv, DSparkDeepseekV4ForCausalLM`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/dspark.py` modified +17/-60 (77 lines); hunks: -234,67 +234,24 @@ def _insert_context_kv(; symbols: _insert_context_kv, DSparkDeepseekV4ForCausalLM
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/dspark.py
@@ -234,67 +234,24 @@ def _insert_context_kv(
-    """RoPE + quant + paged-cache insert of (already kv_norm'd) context KV.
-    Reuses the DSV4 fused insert ops (which also process a query; we pass a dummy
-    query and discard it, since context tokens have no query). Mirrors
-    ``DeepseekV4Attention._fused_qnorm_rope_kv_insert``.
-    """
-    swa_cache = attn.swa_cache_layer.kv_cache
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/dspark.py` modified +17/-60
- Risk and verification: The diff ships test coverage in `tests/kernels/test_compressor_kv_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #56568 - [Perf][DSV4.1] Pad shared experts for native MegaMoE fusion

- Link: https://github.com/vllm-project/vllm/pull/56568
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v4_mega_moe.py`, `vllm/models/deepseek_v4/nvidia/model.py`; associated commits `03f67b3ad1e6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +128/-23, 259 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_deepseek_v4_mega_moe.py` modified +80/-18 (98 lines); hunks: -367,17 +367,21 @@ def test_deepseek_v4_mega_moe_padding_preserves_weights(mo...; -402,6 +406,7 @@ def fp8_fp4_mega_moe(; symbols: test_deepseek_v4_mega_moe_padding_preserves_weights, test_deepseek_v4_mega_moe_finalizes_native_shared_expert_weights, FakeDeepGemm, get_symm_buffer_for_mega_moe, touching `test_deepseek_v4_mega_moe_padding_preserves_weights, test_deepseek_v4_mega_moe_finalizes_native_shared_expert_weights, FakeDeepGemm`; `vllm/models/deepseek_v4/nvidia/model.py` modified +48/-5 (53 lines); hunks: -204,6 +204,7 @@ def __init__(; -386,6 +387,17 @@ def _finalize_shared_expert_weights(; symbols: __init__, _finalize_shared_expert_weights, _prepare_shared_expert_scale, touching `__init__, _finalize_shared_expert_weights, _prepare_shared_expert_scale`.
- Code diff details:
  - `tests/models/test_deepseek_v4_mega_moe.py` modified +80/-18 (98 lines); hunks: -367,17 +367,21 @@ def test_deepseek_v4_mega_moe_padding_preserves_weights(mo...; -402,6 +406,7 @@ def fp8_fp4_mega_moe(; symbols: test_deepseek_v4_mega_moe_padding_preserves_weights, test_deepseek_v4_mega_moe_finalizes_native_shared_expert_weights, FakeDeepGemm, get_symm_buffer_for_mega_moe
  - `vllm/models/deepseek_v4/nvidia/model.py` modified +48/-5 (53 lines); hunks: -204,6 +204,7 @@ def __init__(; -386,6 +387,17 @@ def _finalize_shared_expert_weights(; symbols: __init__, _finalize_shared_expert_weights, _prepare_shared_expert_scale
- Key code excerpts:

```diff
diff -- tests/models/test_deepseek_v4_mega_moe.py
@@ -367,17 +367,21 @@ def test_deepseek_v4_mega_moe_padding_preserves_weights(monkeypatch, intermediat
-        pytest.param(5120, 2304, 32, False, False, id="deepseek-v41-flash"),
+        pytest.param(5120, 2304, 32, True, False, id="deepseek-v41-flash"),
+        pytest.param(128, 2304, 128, True, False, id="padded-block128"),
+        pytest.param(5120, 2304, 32, True, True, id="deepseek-v41-flash-mxfp8"),
+        pytest.param(128, 2304, 128, False, False, id="padded-packed-scale-fallback"),
-    """V4.1-Flash's routed padding must preserve the serial shared-expert fallback."""
diff -- vllm/models/deepseek_v4/nvidia/model.py
@@ -204,6 +204,7 @@ def __init__(
+        self.unpadded_intermediate_size = intermediate_size
@@ -386,6 +387,17 @@ def _finalize_shared_expert_weights(
+        unpadded_size = self.unpadded_intermediate_size * self.num_shared_experts
+        padding = self.intermediate_size * self.num_shared_experts - unpadded_size
+        pad_weights = (
+            padding > 0
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_deepseek_v4_mega_moe.py` modified +80/-18
  - runtime: `vllm/models/deepseek_v4/nvidia/model.py` modified +48/-5
- Risk and verification: The diff ships test coverage in `tests/models/test_deepseek_v4_mega_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #56935 - [Model][DSv4.1] FlashMLA mega attention and the NVFP4 compressed KV cache

- Link: https://github.com/vllm-project/vllm/pull/56935
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `benchmarks/kernels/benchmark_dsv41_mega_attn.py`, `tests/kernels/test_dsv41_mega_attn_layouts.py`, `tests/kernels/test_fused_deepseek_v4_qnorm_rope_kv_insert.py`, `vllm/models/deepseek_v41/amd/rocm.py`, `vllm/models/deepseek_v41/attention.py` and 14 files; associated commits `d6a1677d5504`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 20 files, +1811/-156, 2550 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` added +497/-0 (497 lines); hunks: -0,0 +1,497; symbols: is_flashmla_mega_attn_supported, alloc_mega_attn_output, _token_slice, DeepseekV4MegaAttnAttention, touching `is_flashmla_mega_attn_supported, alloc_mega_attn_output, _token_slice`; `vllm/models/deepseek_v41/attention.py` modified +150/-54 (204 lines); hunks: -44,6 +44,7; -127,34 +128,40 @@ def _use_v41_mxfp8_kv_record() -> bool:; symbols: _use_v41_mxfp8_kv_record, _resolve_dsv4_kv_cache_dtype, DeepseekV4Attention, accepts_unnormed_unroped_query, touching `_use_v41_mxfp8_kv_record, _resolve_dsv4_kv_cache_dtype, DeepseekV4Attention`; `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +96/-2 (98 lines); hunks: -43,10 +43,16; -496,6 +502,73 @@ def _dequantize_and_gather_k_mxfp8_kernel(; symbols: _dequantize_and_gather_k_mxfp8_kernel, _dequantize_and_gather_k_nvfp4_kernel, dequantize_and_gather_k_cache_triton, dequantize_and_gather_k_cache, touching `_dequantize_and_gather_k_mxfp8_kernel, _dequantize_and_gather_k_nvfp4_kernel, dequantize_and_gather_k_cache_triton`; `vllm/models/deepseek_v41/common/ops/fused_layout.py` added +86/-0 (86 lines); hunks: -0,0 +1,86; symbols: q_fused_permutation, o_fused_permutation, o_fused_chunk_permutation, permute_q_to_fused, touching `q_fused_permutation, o_fused_permutation, o_fused_chunk_permutation`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` added +497/-0 (497 lines); hunks: -0,0 +1,497; symbols: is_flashmla_mega_attn_supported, alloc_mega_attn_output, _token_slice, DeepseekV4MegaAttnAttention
  - `vllm/models/deepseek_v41/attention.py` modified +150/-54 (204 lines); hunks: -44,6 +44,7; -127,34 +128,40 @@ def _use_v41_mxfp8_kv_record() -> bool:; symbols: _use_v41_mxfp8_kv_record, _resolve_dsv4_kv_cache_dtype, DeepseekV4Attention, accepts_unnormed_unroped_query
  - `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +96/-2 (98 lines); hunks: -43,10 +43,16; -496,6 +502,73 @@ def _dequantize_and_gather_k_mxfp8_kernel(; symbols: _dequantize_and_gather_k_mxfp8_kernel, _dequantize_and_gather_k_nvfp4_kernel, dequantize_and_gather_k_cache_triton, dequantize_and_gather_k_cache
  - `vllm/models/deepseek_v41/common/ops/fused_layout.py` added +86/-0 (86 lines); hunks: -0,0 +1,86; symbols: q_fused_permutation, o_fused_permutation, o_fused_chunk_permutation, permute_q_to_fused
  - `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py` modified +71/-13 (84 lines); hunks: -4,6 +4,7; -232,13 +233,14 @@ def rope_quant_insert(; symbols: rope_quant_insert, _rope_quant_insert_mxfp8_kernel, _rope_quant_insert_nvfp4_kernel, _rope_plain_insert_kernel
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py
@@ -0,0 +1,497 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""DeepSeek V4.1 attention on FlashMLA's mega-attention kernel (SM100).
+One kernel does Q RoPE, sparse attention, the inverse RoPE of the output and
+its FP8 cast, and writes straight into the buffer ``wo_a`` consumes. So the
+layer declares ``accepts_unnormed_unroped_query`` -- the kernel RoPEs Q itself,
diff -- vllm/models/deepseek_v41/attention.py
@@ -44,6 +44,7 @@
+from vllm.config.cache import CacheDType
@@ -127,34 +128,40 @@ def _use_v41_mxfp8_kv_record() -> bool:
-    kv_cache_dtype: str,
+    kv_cache_dtype: CacheDType,
-) -> tuple[str, torch.dtype]:
+    packed_kv_cache_dtype: CacheDType = "fp8_ds_mla",
diff -- vllm/models/deepseek_v41/common/ops/cache_utils.py
@@ -43,10 +43,16 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` added +497/-0; `vllm/models/deepseek_v41/attention.py` modified +150/-54; `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +96/-2; `vllm/models/deepseek_v41/common/ops/fused_layout.py` added +86/-0; `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py` modified +71/-13; `vllm/models/deepseek_v41/sparse_mla.py` modified +51/-0
- Risk and verification: The diff ships test coverage in `tests/kernels/test_compressor_kv_cache.py`, `tests/kernels/test_dsv41_mega_attn_layouts.py`, `tests/kernels/test_fused_deepseek_v4_qnorm_rope_kv_insert.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57152 - [Bugfix][Model] Restore causal image SWA for DeepSeek V4.1

- Link: https://github.com/vllm-project/vllm/pull/57152
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/v1/attention/test_deepseek_v4_swa_visible.py`, `vllm/models/deepseek_v41/attention.py`, `vllm/models/deepseek_v41/common/ops/cache_utils.py`, `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py`, `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` and 7 files; associated commits `9f9e1dac26ff`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +122/-174, 606 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +31/-108 (139 lines); hunks: -818,16 +818,12 @@ def combine_topk_swa_indices(; -856,9 +852,6 @@ def combine_topk_swa_indices(; symbols: combine_topk_swa_indices, CompileKey, kernel, touching `combine_topk_swa_indices, CompileKey, kernel`; `vllm/models/deepseek_v41/nvidia/flashmla.py` modified +2/-19 (21 lines); hunks: -120,9 +120,7 @@ def forward_mqa(; -303,7 +301,7 @@ def _forward_prefill(; symbols: forward_mqa, _forward_prefill, touching `forward_mqa, _forward_prefill`; `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` modified +2/-17 (19 lines); hunks: -311,7 +311,7 @@ def _reserve_prefill_workspace(self, q: torch.Tensor) -> None:; -411,7 +411,7 @@ def _forward_prefill_mega(; symbols: _reserve_prefill_workspace, _forward_prefill_mega, touching `_reserve_prefill_workspace, _forward_prefill_mega`; `vllm/models/deepseek_v41/attention.py` modified +0/-8 (8 lines); hunks: -290,13 +290,6 @@ def __init__(; -578,7 +571,6 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +31/-108 (139 lines); hunks: -818,16 +818,12 @@ def combine_topk_swa_indices(; -856,9 +852,6 @@ def combine_topk_swa_indices(; symbols: combine_topk_swa_indices, CompileKey, kernel
  - `vllm/models/deepseek_v41/nvidia/flashmla.py` modified +2/-19 (21 lines); hunks: -120,9 +120,7 @@ def forward_mqa(; -303,7 +301,7 @@ def _forward_prefill(; symbols: forward_mqa, _forward_prefill
  - `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` modified +2/-17 (19 lines); hunks: -311,7 +311,7 @@ def _reserve_prefill_workspace(self, q: torch.Tensor) -> None:; -411,7 +411,7 @@ def _forward_prefill_mega(; symbols: _reserve_prefill_workspace, _forward_prefill_mega
  - `vllm/models/deepseek_v41/attention.py` modified +0/-8 (8 lines); hunks: -290,13 +290,6 @@ def __init__(; -578,7 +571,6 @@ def __init__(; symbols: __init__
  - `vllm/transformers_utils/configs/deepseek_v41.py` modified +0/-8 (8 lines); hunks: -60,11 +60,3 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/common/ops/cache_utils.py
@@ -818,16 +818,12 @@ def combine_topk_swa_indices(
-    left_visible: torch.Tensor | None = None,
-    right_visible: torch.Tensor | None = None,
-    max_image_tokens: int = 0,
-    # max_image_tokens widens the SWA column region for in-image
-    # bidirectional visibility; the width is fixed per model so the
-    # caller-provided workspace stays valid on image-free batches.
diff -- vllm/models/deepseek_v41/nvidia/flashmla.py
@@ -120,9 +120,7 @@ def forward_mqa(
-            combined_topk = round_up(
-                top_k + self.window_size + self.max_image_tokens, 128
-            )
+            combined_topk = round_up(top_k + self.window_size, 128)
@@ -303,7 +301,7 @@ def _forward_prefill(
-        combined_topk = round_up(top_k + self.window_size + self.max_image_tokens, 128)
diff -- vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py
@@ -311,7 +311,7 @@ def _reserve_prefill_workspace(self, q: torch.Tensor) -> None:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +31/-108; `vllm/models/deepseek_v41/nvidia/flashmla.py` modified +2/-19; `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` modified +2/-17; `vllm/models/deepseek_v41/attention.py` modified +0/-8; `vllm/transformers_utils/configs/deepseek_v41.py` modified +0/-8; `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` modified +0/-4
  - tests: `tests/v1/attention/test_deepseek_v4_swa_visible.py` modified +81/-6
- Risk and verification: The diff ships test coverage in `tests/v1/attention/test_deepseek_v4_swa_visible.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57204 - [Perf][DSV4.1] Remove MegaMoE padding and shared padding workaround

- Link: https://github.com/vllm-project/vllm/pull/57204
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v4_mega_moe.py`, `vllm/models/deepseek_v4/nvidia/model.py`; associated commits `30b847c1fa54`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +42/-157, 313 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_deepseek_v4_mega_moe.py` modified +37/-92 (129 lines); hunks: -300,8 +300,10 @@ def test_deepseek_v4_mega_moe_weight_loader_uses_ep_expert_...; -333,50 +335,35 @@ def test_deepseek_v4_mega_moe_padding_preserves_weights(mo...; symbols: test_deepseek_v4_mega_moe_weight_loader_uses_ep_expert_ownership, test_deepseek_v4_mega_moe_padding_preserves_weights, test_deepseek_v4_mega_moe_preserves_checkpoint_dimensions, test_deepseek_v4_mega_moe_finalizes_native_shared_expert_weights, touching `test_deepseek_v4_mega_moe_weight_loader_uses_ep_expert_ownership, test_deepseek_v4_mega_moe_padding_preserves_weights, test_deepseek_v4_mega_moe_preserves_checkpoint_dimensions`; `vllm/models/deepseek_v4/nvidia/model.py` modified +5/-65 (70 lines); hunks: -204,7 +204,6 @@ def __init__(; -387,17 +386,6 @@ def _finalize_shared_expert_weights(; symbols: __init__, _finalize_shared_expert_weights, _prepare_shared_expert_scale, touching `__init__, _finalize_shared_expert_weights, _prepare_shared_expert_scale`.
- Code diff details:
  - `tests/models/test_deepseek_v4_mega_moe.py` modified +37/-92 (129 lines); hunks: -300,8 +300,10 @@ def test_deepseek_v4_mega_moe_weight_loader_uses_ep_expert_...; -333,50 +335,35 @@ def test_deepseek_v4_mega_moe_padding_preserves_weights(mo...; symbols: test_deepseek_v4_mega_moe_weight_loader_uses_ep_expert_ownership, test_deepseek_v4_mega_moe_padding_preserves_weights, test_deepseek_v4_mega_moe_preserves_checkpoint_dimensions, test_deepseek_v4_mega_moe_finalizes_native_shared_expert_weights
  - `vllm/models/deepseek_v4/nvidia/model.py` modified +5/-65 (70 lines); hunks: -204,7 +204,6 @@ def __init__(; -387,17 +386,6 @@ def _finalize_shared_expert_weights(; symbols: __init__, _finalize_shared_expert_weights, _prepare_shared_expert_scale
- Key code excerpts:

```diff
diff -- tests/models/test_deepseek_v4_mega_moe.py
@@ -300,8 +300,10 @@ def test_deepseek_v4_mega_moe_weight_loader_uses_ep_expert_ownership():
-def test_deepseek_v4_mega_moe_padding_preserves_weights(monkeypatch, intermediate_size):
-    """Pad gate/up separately and zero every added down-projection column."""
+def test_deepseek_v4_mega_moe_preserves_checkpoint_dimensions(
+    monkeypatch, intermediate_size
+):
+    """Keep native widths so V4.1 routed and shared experts can fuse."""
diff -- vllm/models/deepseek_v4/nvidia/model.py
@@ -204,7 +204,6 @@ def __init__(
-        self.unpadded_intermediate_size = intermediate_size
@@ -387,17 +386,6 @@ def _finalize_shared_expert_weights(
-        unpadded_size = self.unpadded_intermediate_size * self.num_shared_experts
-        padding = self.intermediate_size * self.num_shared_experts - unpadded_size
-        pad_weights = (
-            padding > 0
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_deepseek_v4_mega_moe.py` modified +37/-92
  - runtime: `vllm/models/deepseek_v4/nvidia/model.py` modified +5/-65
- Risk and verification: The diff ships test coverage in `tests/models/test_deepseek_v4_mega_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #56266 - [DSv4.1] Integrate Mega-Gate from DeepGEMM

- Link: https://github.com/vllm-project/vllm/pull/56266
- Status/date: merged / 2026-09-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v4_mega_moe.py`, `vllm/models/deepseek_v4/nvidia/dspark.py`, `vllm/models/deepseek_v4/nvidia/model.py`, `vllm/models/deepseek_v4/nvidia/mtp.py`, `vllm/models/deepseek_v41/nvidia/dspark.py` and 6 files; associated commits `41f9104fa649`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +369/-35, 782 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_deepseek_v4_mega_moe.py` modified +138/-12 (150 lines); hunks: -15,13 +15,15; -33,6 +35,7; symbols: v41_moe_config, test_deepseek_v41_moe_routes_without_hash_table, touching `v41_moe_config, test_deepseek_v41_moe_routes_without_hash_table`; `vllm/models/deepseek_v4/nvidia/model.py` modified +110/-19 (129 lines); hunks: -98,6 +98,37; -803,6 +834,10 @@ def __init__(; symbols: MegaGateRoutingMetadata, prepare_mega_gate_routing_metadata, DeepseekV4MLP, __init__, touching `MegaGateRoutingMetadata, prepare_mega_gate_routing_metadata, DeepseekV4MLP`; `vllm/models/deepseek_v4/nvidia/mtp.py` modified +20/-1 (21 lines); hunks: -20,6 +20,7; -51,6 +52,7; symbols: __init__, forward, touching `__init__, forward`; `vllm/models/deepseek_v41/nvidia/model.py` modified +15/-1 (16 lines); hunks: -61,7 +61,9; -339,6 +341,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `tests/models/test_deepseek_v4_mega_moe.py` modified +138/-12 (150 lines); hunks: -15,13 +15,15; -33,6 +35,7; symbols: v41_moe_config, test_deepseek_v41_moe_routes_without_hash_table
  - `vllm/models/deepseek_v4/nvidia/model.py` modified +110/-19 (129 lines); hunks: -98,6 +98,37; -803,6 +834,10 @@ def __init__(; symbols: MegaGateRoutingMetadata, prepare_mega_gate_routing_metadata, DeepseekV4MLP, __init__
  - `vllm/models/deepseek_v4/nvidia/mtp.py` modified +20/-1 (21 lines); hunks: -20,6 +20,7; -51,6 +52,7; symbols: __init__, forward
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +15/-1 (16 lines); hunks: -61,7 +61,9; -339,6 +341,7 @@ def forward(; symbols: forward
  - `vllm/models/deepseek_v4/nvidia/dspark.py` modified +14/-0 (14 lines); hunks: -17,6 +17,7; -51,12 +52,14; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- tests/models/test_deepseek_v4_mega_moe.py
@@ -15,13 +15,15 @@
+    prepare_mega_gate_routing_metadata,
+from vllm.utils.torch_utils import set_default_torch_dtype
@@ -33,6 +35,7 @@
+            dtype=torch.bfloat16,
@@ -63,28 +66,52 @@ def v41_moe_config(dist_init):
+@pytest.mark.parametrize("use_cudagraph", [False, True])
diff -- vllm/models/deepseek_v4/nvidia/model.py
@@ -98,6 +98,37 @@
+class MegaGateRoutingMetadata(typing.NamedTuple):
+    safe_hash_input_ids: torch.Tensor | None
+    image_token_mask: torch.Tensor | None
+    hash_token_mask: torch.Tensor | None
+def prepare_mega_gate_routing_metadata(
+    input_ids: torch.Tensor,
diff -- vllm/models/deepseek_v4/nvidia/mtp.py
@@ -20,6 +20,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_deepseek_v4_mega_moe.py` modified +138/-12
  - runtime: `vllm/models/deepseek_v4/nvidia/model.py` modified +110/-19; `vllm/models/deepseek_v4/nvidia/mtp.py` modified +20/-1; `vllm/models/deepseek_v41/nvidia/model.py` modified +15/-1; `vllm/models/deepseek_v4/nvidia/dspark.py` modified +14/-0; `vllm/models/deepseek_v41/nvidia/dspark.py` modified +14/-0
- Risk and verification: The diff ships test coverage in `tests/kernels/test_mhc_kernels.py`, `tests/models/test_deepseek_v4_mega_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57432 - [Bugfix][DSv4.1] Fix FlashInfer DSpark non-causal attention

- Link: https://github.com/vllm-project/vllm/pull/57432
- Status/date: merged / 2026-09-17
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py`; associated commits `80447d276559`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +214/-6, 262 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` modified +62/-6 (68 lines); hunks: -26,7 +26,11; -183,6 +187,39 @@ class DeepseekSparseSWAFlashInferMetadataBuilder(DeepseekV4...; symbols: DeepseekSparseSWAFlashInferMetadataBuilder, __init__, build, DeepseekSparseSWAFlashInferBackend, touching `DeepseekSparseSWAFlashInferMetadataBuilder, __init__, build`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` modified +62/-6 (68 lines); hunks: -26,7 +26,11; -183,6 +187,39 @@ class DeepseekSparseSWAFlashInferMetadataBuilder(DeepseekV4...; symbols: DeepseekSparseSWAFlashInferMetadataBuilder, __init__, build, DeepseekSparseSWAFlashInferBackend
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py
@@ -26,7 +26,11 @@
-from vllm.v1.attention.backend import AttentionCGSupport, MultipleOf
+from vllm.v1.attention.backend import (
+    AttentionCGSupport,
+    CommonAttentionMetadata,
+    MultipleOf,
+)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` modified +62/-6
- Risk and verification: The diff ships test coverage in `tests/v1/attention/test_dspark_noncausal_sparse_mla.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #56227 - [Feat][Model] Support encoder-side SWA-bounded replay for DeepSeek-V4.1-Flash

- Link: https://github.com/vllm-project/vllm/pull/56227
- Status/date: merged / 2026-09-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v41_replay_start.py`, `tests/v1/attention/test_deepseek_v4_swa_visible.py`, `tests/v1/attention/test_indexer_deepseek_v4_slot_mapping.py`, `vllm/models/deepseek_v4/amd/rocm.py`, `vllm/models/deepseek_v4/sparse_mla.py` and 11 files; associated commits `1dc2d854c120`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 30 files, +1067/-38, 1949 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/model_state.py` modified +143/-2 (145 lines); hunks: -2,15 +2,23; -41,14 +49,69 @@ def _gather_lookback_kernel(; symbols: _gather_lookback_kernel, _pad_replayed_slots_kernel, ReplayAttnMetadata, __init__, touching `_gather_lookback_kernel, _pad_replayed_slots_kernel, ReplayAttnMetadata`; `tests/models/test_deepseek_v41_replay_start.py` added +112/-0 (112 lines); hunks: -0,0 +1,112; symbols: state, prepare_attn, _batch, _prepare, touching `state, prepare_attn, _batch`; `vllm/models/deepseek_v41/attention.py` modified +20/-0 (20 lines); hunks: -512,6 +512,25 @@ def __init__(; -522,6 +541,7 @@ def __init__(; symbols: __init__, touching `__init__`; `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +13/-0 (13 lines); hunks: -978,6 +978,10 @@ def kernel(; -1124,6 +1128,8 @@ def build_flashinfer_mixed_sparse_indices(; symbols: kernel, build_flashinfer_mixed_sparse_indices, _build_flashinfer_mixed_sparse_indices_kernel, touching `kernel, build_flashinfer_mixed_sparse_indices, _build_flashinfer_mixed_sparse_indices_kernel`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/model_state.py` modified +143/-2 (145 lines); hunks: -2,15 +2,23; -41,14 +49,69 @@ def _gather_lookback_kernel(; symbols: _gather_lookback_kernel, _pad_replayed_slots_kernel, ReplayAttnMetadata, __init__
  - `tests/models/test_deepseek_v41_replay_start.py` added +112/-0 (112 lines); hunks: -0,0 +1,112; symbols: state, prepare_attn, _batch, _prepare
  - `vllm/models/deepseek_v41/attention.py` modified +20/-0 (20 lines); hunks: -512,6 +512,25 @@ def __init__(; -522,6 +541,7 @@ def __init__(; symbols: __init__
  - `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +13/-0 (13 lines); hunks: -978,6 +978,10 @@ def kernel(; -1124,6 +1128,8 @@ def build_flashinfer_mixed_sparse_indices(; symbols: kernel, build_flashinfer_mixed_sparse_indices, _build_flashinfer_mixed_sparse_indices_kernel
  - `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` modified +6/-1 (7 lines); hunks: -200,8 +200,11 @@ def build(; -375,6 +378,7 @@ def _build_sparse_index_metadata(; symbols: build, _build_sparse_index_metadata
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/model_state.py
@@ -2,15 +2,23 @@
+import numpy as np
-from vllm.config import VllmConfig
+from vllm.config import CUDAGraphMode, VllmConfig
+from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadataBuilder
+from vllm.v1.attention.backends.utils import PAD_SLOT_ID
+from vllm.v1.core.sched.output import NewRequestData
diff -- tests/models/test_deepseek_v41_replay_start.py
@@ -0,0 +1,112 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""SWA bounded replay in DeepseekV41ModelState: the batch's replay starts reach
+the sliding-window builders, and the replayed tokens' slots are padded in the
+prefix-cacheable groups only."""
+from dataclasses import replace
diff -- vllm/models/deepseek_v41/attention.py
@@ -512,6 +512,25 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/model_state.py` modified +143/-2; `vllm/models/deepseek_v41/attention.py` modified +20/-0; `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +13/-0; `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` modified +6/-1; `vllm/models/deepseek_v4/amd/rocm.py` modified +2/-0; `vllm/models/deepseek_v41/amd/rocm.py` modified +2/-0
  - tests: `tests/models/test_deepseek_v41_replay_start.py` added +112/-0
- Risk and verification: The diff ships test coverage in `tests/models/test_deepseek_v41_replay_start.py`, `tests/v1/attention/test_deepseek_v4_swa_visible.py`, `tests/v1/attention/test_dspark_noncausal_sparse_mla.py`, `tests/v1/attention/test_indexer_deepseek_v4_slot_mapping.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57604 - [Perf][DSV4.1] Optimize MegaMoE staging and NVFP4 cache gathers

- Link: https://github.com/vllm-project/vllm/pull/57604
- Status/date: merged / 2026-09-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v4_mega_moe.py`, `vllm/models/deepseek_v4/nvidia/ops/prepare_megamoe.py`, `vllm/models/deepseek_v41/common/ops/cache_utils.py`, `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py`; associated commits `50d812b66a69`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +130/-62, 369 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v4/nvidia/ops/prepare_megamoe.py` modified +43/-24 (67 lines); hunks: -12,7 +12,7; -40,27 +40,32 @@ def _prepare_megamoe_inputs_kernel(; symbols: _prepare_megamoe_inputs_kernel, prepare_megamoe_inputs, touching `_prepare_megamoe_inputs_kernel, prepare_megamoe_inputs`; `tests/models/test_deepseek_v4_mega_moe.py` modified +13/-9 (22 lines); hunks: -686,12 +686,14 @@ def forward(self, hidden_states):; -846,6 +848,7 @@ def test_deepseek_v4_mega_moe_stages_shared_scale_tma_layout...; symbols: forward, test_deepseek_v4_mega_moe_fused_input_staging_is_bitwise_exact, test_deepseek_v4_mega_moe_stages_shared_scale_tma_layout, test_deepseek_v4_pwal_hook_finalizes_mega_moe_and_mhc_broadcast, touching `forward, test_deepseek_v4_mega_moe_fused_input_staging_is_bitwise_exact, test_deepseek_v4_mega_moe_stages_shared_scale_tma_layout`; `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +5/-1 (6 lines); hunks: -584,7 +584,11 @@ def dequantize_and_gather_k_cache_triton(; symbols: dequantize_and_gather_k_cache_triton, touching `dequantize_and_gather_k_cache_triton`; `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` modified +1/-1 (2 lines); hunks: -422,7 +422,7 @@ def _forward_prefill_mega(; symbols: _forward_prefill_mega, touching `_forward_prefill_mega`.
- Code diff details:
  - `vllm/models/deepseek_v4/nvidia/ops/prepare_megamoe.py` modified +43/-24 (67 lines); hunks: -12,7 +12,7; -40,27 +40,32 @@ def _prepare_megamoe_inputs_kernel(; symbols: _prepare_megamoe_inputs_kernel, prepare_megamoe_inputs
  - `tests/models/test_deepseek_v4_mega_moe.py` modified +13/-9 (22 lines); hunks: -686,12 +686,14 @@ def forward(self, hidden_states):; -846,6 +848,7 @@ def test_deepseek_v4_mega_moe_stages_shared_scale_tma_layout...; symbols: forward, test_deepseek_v4_mega_moe_fused_input_staging_is_bitwise_exact, test_deepseek_v4_mega_moe_stages_shared_scale_tma_layout, test_deepseek_v4_pwal_hook_finalizes_mega_moe_and_mhc_broadcast
  - `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +5/-1 (6 lines); hunks: -584,7 +584,11 @@ def dequantize_and_gather_k_cache_triton(; symbols: dequantize_and_gather_k_cache_triton
  - `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` modified +1/-1 (2 lines); hunks: -422,7 +422,7 @@ def _forward_prefill_mega(; symbols: _forward_prefill_mega
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v4/nvidia/ops/prepare_megamoe.py
@@ -12,7 +12,7 @@
-@triton.jit
+@triton.jit(do_not_specialize=["num_tokens"])
@@ -40,27 +40,32 @@ def _prepare_megamoe_inputs_kernel(
+    num_tokens,
+    BLOCK_M: tl.constexpr,
-    token_id = tl.program_id(0)
diff -- tests/models/test_deepseek_v4_mega_moe.py
@@ -686,12 +686,14 @@ def forward(self, hidden_states):
-def test_deepseek_v4_mega_moe_fused_input_staging_is_bitwise_exact():
+@pytest.mark.parametrize("num_tokens", [7, 63, 64, 65, 127, 128, 135, 434, 16384])
+@pytest.mark.parametrize("hidden_size", [256, 5120])
+def test_deepseek_v4_mega_moe_fused_input_staging_is_bitwise_exact(
+    num_tokens, hidden_size
+):
diff -- vllm/models/deepseek_v41/common/ops/cache_utils.py
@@ -584,7 +584,11 @@ def dequantize_and_gather_k_cache_triton(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v4/nvidia/ops/prepare_megamoe.py` modified +43/-24; `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +5/-1; `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` modified +1/-1
  - tests: `tests/models/test_deepseek_v4_mega_moe.py` modified +13/-9
- Risk and verification: The diff ships test coverage in `tests/kernels/test_compressor_kv_cache.py`, `tests/models/test_deepseek_v4_mega_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #56625 - [DSV4.1] Add encoder cuda graph support for deepseek-v4.1-flash

- Link: https://github.com/vllm-project/vllm/pull/56625
- Status/date: merged / 2026-09-20
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v4/common/vision.py`, `vllm/models/deepseek_v41/amd/vl_model.py`, `vllm/models/deepseek_v41/common/vl_cudagraph.py`, `vllm/models/deepseek_v41/nvidia/vl_model.py`; associated commits `27757dde020e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +599/-63, 809 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/common/vl_cudagraph.py` added +390/-0 (390 lines); hunks: -0,0 +1,390; symbols: DeepseekV4VLEncoderCudaGraphMixin, _encode_image, _build_image_span, _get_grid_list, touching `DeepseekV4VLEncoderCudaGraphMixin, _encode_image, _build_image_span`; `vllm/models/deepseek_v4/common/vision.py` modified +156/-7 (163 lines); hunks: -40,8 +40,7; -52,6 +51,13 @@ def get_vision_cos_sin(; symbols: get_vision_cos_sin, _compute_vision_cos_sin, apply_rotary, touching `get_vision_cos_sin, _compute_vision_cos_sin, apply_rotary`; `vllm/models/deepseek_v41/amd/vl_model.py` modified +12/-28 (40 lines); hunks: -26,6 +26,7; -44,15 +45,12; symbols: _make_deepseek_v4_vl_weights_mapper, DeepseekV41ForCausalLM, _parse_and_validate_image_input, _encode_image, touching `_make_deepseek_v4_vl_weights_mapper, DeepseekV41ForCausalLM, _parse_and_validate_image_input`; `vllm/models/deepseek_v41/nvidia/vl_model.py` modified +12/-28 (40 lines); hunks: -26,6 +26,7; -44,15 +45,12; symbols: _make_deepseek_v4_vl_weights_mapper, DeepseekV41ForCausalLM, _parse_and_validate_image_input, _encode_image, touching `_make_deepseek_v4_vl_weights_mapper, DeepseekV41ForCausalLM, _parse_and_validate_image_input`.
- Code diff details:
  - `vllm/models/deepseek_v41/common/vl_cudagraph.py` added +390/-0 (390 lines); hunks: -0,0 +1,390; symbols: DeepseekV4VLEncoderCudaGraphMixin, _encode_image, _build_image_span, _get_grid_list
  - `vllm/models/deepseek_v4/common/vision.py` modified +156/-7 (163 lines); hunks: -40,8 +40,7; -52,6 +51,13 @@ def get_vision_cos_sin(; symbols: get_vision_cos_sin, _compute_vision_cos_sin, apply_rotary
  - `vllm/models/deepseek_v41/amd/vl_model.py` modified +12/-28 (40 lines); hunks: -26,6 +26,7; -44,15 +45,12; symbols: _make_deepseek_v4_vl_weights_mapper, DeepseekV41ForCausalLM, _parse_and_validate_image_input, _encode_image
  - `vllm/models/deepseek_v41/nvidia/vl_model.py` modified +12/-28 (40 lines); hunks: -26,6 +26,7; -44,15 +45,12; symbols: _make_deepseek_v4_vl_weights_mapper, DeepseekV41ForCausalLM, _parse_and_validate_image_input, _encode_image
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/common/vl_cudagraph.py
@@ -0,0 +1,390 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Encoder CUDA graph support for the DeepSeek-V4.1 vision tower.
+Mixin implementing the ``SupportsEncoderCudaGraph`` protocol
+(``vllm/model_executor/models/interfaces.py``) on top of the shared
+``DeepseekV4ViT``/``DeepseekV4Aligner``. The captured graph packs a whole
diff -- vllm/models/deepseek_v4/common/vision.py
@@ -40,8 +40,7 @@
-@lru_cache(8)
-def get_vision_cos_sin(
+def _compute_vision_cos_sin(
@@ -52,6 +51,13 @@ def get_vision_cos_sin(
+@lru_cache(8)
+def get_vision_cos_sin(
diff -- vllm/models/deepseek_v41/amd/vl_model.py
@@ -26,6 +26,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/common/vl_cudagraph.py` added +390/-0; `vllm/models/deepseek_v4/common/vision.py` modified +156/-7; `vllm/models/deepseek_v41/amd/vl_model.py` modified +12/-28; `vllm/models/deepseek_v41/nvidia/vl_model.py` modified +12/-28
- Risk and verification: The diff ships test coverage in `tests/models/multimodal/generation/test_vit_cudagraph.py`, `tests/models/multimodal/processing/test_tensor_schema.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57434 - [ROCm][DSv4.1][Perf] Reuse the decode topk ragged metadata across layers

- Link: https://github.com/vllm-project/vllm/pull/57434
- Status/date: merged / 2026-09-20
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/amd/rocm.py`; associated commits `1596fa5f8825`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +66/-13, 118 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/rocm.py` modified +66/-13 (79 lines); hunks: -13,7 +13,10; -391,6 +394,10 @@ def _copy_ragged_to_graph_buffers(; symbols: _copy_ragged_to_graph_buffers, DeepseekV4ROCMAiterSparseSWAMetadata, __init__, get_padded_num_q_heads, touching `_copy_ragged_to_graph_buffers, DeepseekV4ROCMAiterSparseSWAMetadata, __init__`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/rocm.py` modified +66/-13 (79 lines); hunks: -13,7 +13,10; -391,6 +394,10 @@ def _copy_ragged_to_graph_buffers(; symbols: _copy_ragged_to_graph_buffers, DeepseekV4ROCMAiterSparseSWAMetadata, __init__, get_padded_num_q_heads
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/rocm.py
@@ -13,7 +13,10 @@
-from vllm.models.deepseek_v41.attention import DeepseekV4Attention
+from vllm.models.deepseek_v41.attention import (
+    DeepseekV4Attention,
+    _replace_layer_index,
+)
@@ -391,6 +394,10 @@ def _copy_ragged_to_graph_buffers(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/rocm.py` modified +66/-13
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/amd/rocm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #57491 - [ROCm][DSv4.1] Keep the Engram tables in host memory on ROCm

- Link: https://github.com/vllm-project/vllm/pull/57491
- Status/date: merged / 2026-09-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/amd/model.py`; associated commits `6dfd87f59658`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +20/-10, 96 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/model.py` modified +5/-1 (6 lines); hunks: -61,9 +61,13.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/model.py` modified +5/-1 (6 lines); hunks: -61,9 +61,13
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/model.py
@@ -61,9 +61,13 @@
-from ..common.engram import Engram, EngramLayout, NgramHashState
+from ..common.engram import EngramLayout, NgramHashState
+# Engram host offload and its prefetch stream are neither ROCm- nor
+# NVIDIA-specific, so they are imported rather than duplicated.
+from ..nvidia.engram import Engram
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/model.py` modified +5/-1
- Risk and verification: The diff ships test coverage in `tests/kernels/test_engram.py`, `tests/test_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57603 - [Perf][DSV4.1] Overlap mHC coefficients for small TP batches

- Link: https://github.com/vllm-project/vllm/pull/57603
- Status/date: merged / 2026-09-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/nvidia/model.py`, `vllm/models/deepseek_v41/nvidia/ops/mega_mhc.py`, `vllm/models/deepseek_v41/nvidia/ops/mhc.py`; associated commits `9b49f9234431`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +357/-46, 645 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/ops/mhc.py` added +117/-0 (117 lines); hunks: -0,0 +1,117; symbols: supports_mhc_overlap, mhc_pre_delayed_overlap, touching `supports_mhc_overlap, mhc_pre_delayed_overlap`; `vllm/models/deepseek_v41/nvidia/model.py` modified +60/-16 (76 lines); hunks: -2,6 +2,7; -17,7 +18,11; symbols: __init__, forward, touching `__init__, forward`; `vllm/models/deepseek_v41/nvidia/ops/mega_mhc.py` modified +29/-1 (30 lines); hunks: -7,6 +7,7; -106,10 +107,37 @@ def mhc_shifted_post_pre(; symbols: mhc_shifted_post_pre, touching `mhc_shifted_post_pre`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/ops/mhc.py` added +117/-0 (117 lines); hunks: -0,0 +1,117; symbols: supports_mhc_overlap, mhc_pre_delayed_overlap
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +60/-16 (76 lines); hunks: -2,6 +2,7; -17,7 +18,11; symbols: __init__, forward
  - `vllm/models/deepseek_v41/nvidia/ops/mega_mhc.py` modified +29/-1 (30 lines); hunks: -7,6 +7,7; -106,10 +107,37 @@ def mhc_shifted_post_pre(; symbols: mhc_shifted_post_pre
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/ops/mhc.py
@@ -0,0 +1,117 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Split shifted mHC pre so coefficient generation can overlap the sublayer."""
+from functools import partial
+import torch
+from vllm.config import VllmConfig
diff -- vllm/models/deepseek_v41/nvidia/model.py
@@ -2,6 +2,7 @@
+from functools import partial
@@ -17,7 +18,11 @@
-from vllm.forward_context import get_forward_context, is_forward_context_available
+from vllm.forward_context import (
+    get_forward_context,
+    in_piecewise_cudagraph,
diff -- vllm/models/deepseek_v41/nvidia/ops/mega_mhc.py
@@ -7,6 +7,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/ops/mhc.py` added +117/-0; `vllm/models/deepseek_v41/nvidia/model.py` modified +60/-16; `vllm/models/deepseek_v41/nvidia/ops/mega_mhc.py` modified +29/-1
- Risk and verification: The diff ships test coverage in `tests/kernels/test_mhc_kernels.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57643 - [Perf][DSV4.1] Fuse TP all-reduce with mHC input preparation

- Link: https://github.com/vllm-project/vllm/pull/57643
- Status/date: merged / 2026-09-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v4/nvidia/model.py`, `vllm/models/deepseek_v41/nvidia/model.py`, `vllm/models/deepseek_v41/nvidia/ops/mega_mhc.py`, `vllm/models/deepseek_v41/nvidia/ops/mhc.py`; associated commits `9a70c233cd5d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +549/-105, 890 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/ops/mhc.py` modified +156/-4 (160 lines); hunks: -1,15 +1,26; -29,6 +40,20 @@ def supports_mhc_overlap(vllm_config: VllmConfig) -> bool:; symbols: supports_mhc_overlap, supports_mhc_all_reduce, mhc_pre_delayed_overlap, touching `supports_mhc_overlap, supports_mhc_all_reduce, mhc_pre_delayed_overlap`; `vllm/models/deepseek_v41/nvidia/ops/mega_mhc.py` modified +0/-98 (98 lines); hunks: -5,10 +5,6; -88,97 +84,3 @@ def mhc_shifted_post_pre_deep_gemm(; symbols: mhc_shifted_post_pre_deep_gemm, mhc_shifted_post_pre, touching `mhc_shifted_post_pre_deep_gemm, mhc_shifted_post_pre`; `vllm/models/deepseek_v41/nvidia/model.py` modified +19/-2 (21 lines); hunks: -17,6 +17,7; -88,10 +89,11; symbols: __init__, forward, touching `__init__, forward`; `vllm/models/deepseek_v4/nvidia/model.py` modified +3/-0 (3 lines); hunks: -793,6 +793,7 @@ def __init__(; -804,6 +805,7 @@ def __init__(; symbols: __init__, _init_fused_moe_experts, touching `__init__, _init_fused_moe_experts`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/ops/mhc.py` modified +156/-4 (160 lines); hunks: -1,15 +1,26; -29,6 +40,20 @@ def supports_mhc_overlap(vllm_config: VllmConfig) -> bool:; symbols: supports_mhc_overlap, supports_mhc_all_reduce, mhc_pre_delayed_overlap
  - `vllm/models/deepseek_v41/nvidia/ops/mega_mhc.py` modified +0/-98 (98 lines); hunks: -5,10 +5,6; -88,97 +84,3 @@ def mhc_shifted_post_pre_deep_gemm(; symbols: mhc_shifted_post_pre_deep_gemm, mhc_shifted_post_pre
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +19/-2 (21 lines); hunks: -17,6 +17,7; -88,10 +89,11; symbols: __init__, forward
  - `vllm/models/deepseek_v4/nvidia/model.py` modified +3/-0 (3 lines); hunks: -793,6 +793,7 @@ def __init__(; -804,6 +805,7 @@ def __init__(; symbols: __init__, _init_fused_moe_experts
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/ops/mhc.py
@@ -1,15 +1,26 @@
-"""Split shifted mHC pre so coefficient generation can overlap the sublayer."""
+"""Dispatch DSV4.1 mHC operations and overlap coefficient generation."""
+from typing import TYPE_CHECKING, cast
+from vllm.distributed import get_tp_group
+from vllm.model_executor.kernels.mhc.tilelang import (
+    mhc_fused_post_pre_delayed_tilelang,
diff -- vllm/models/deepseek_v41/nvidia/ops/mega_mhc.py
@@ -5,10 +5,6 @@
-from vllm.model_executor.kernels.mhc.tilelang import (
-    mhc_fused_post_pre_delayed_tilelang,
-    mhc_post_tilelang,
-)
@@ -88,97 +84,3 @@ def mhc_shifted_post_pre_deep_gemm(
-def mhc_shifted_post_pre(
diff -- vllm/models/deepseek_v41/nvidia/model.py
@@ -17,6 +17,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/ops/mhc.py` modified +156/-4; `vllm/models/deepseek_v41/nvidia/ops/mega_mhc.py` modified +0/-98; `vllm/models/deepseek_v41/nvidia/model.py` modified +19/-2; `vllm/models/deepseek_v4/nvidia/model.py` modified +3/-0
- Risk and verification: The diff ships test coverage in `tests/distributed/test_custom_all_reduce.py`, `tests/distributed/test_engram_dp_shard.py`, `tests/kernels/test_mhc_kernels.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57874 - [Bugfix][DSV4.1] Restrict mHC overlap to full CUDA graphs

- Link: https://github.com/vllm-project/vllm/pull/57874
- Status/date: merged / 2026-09-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/nvidia/model.py`, `vllm/models/deepseek_v41/nvidia/ops/mega_mhc.py`, `vllm/models/deepseek_v41/nvidia/ops/mhc.py`; associated commits `67513c8b67e2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +45/-11, 108 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/ops/mega_mhc.py` modified +16/-0 (16 lines); hunks: -28,6 +28,22 @@ def is_mega_mhc_supported(hidden_size: int, hc_mult: int) ->...; symbols: is_mega_mhc_supported, can_use_mega_mhc, mhc_shifted_post_pre_deep_gemm, touching `is_mega_mhc_supported, can_use_mega_mhc, mhc_shifted_post_pre_deep_gemm`; `vllm/models/deepseek_v41/nvidia/ops/mhc.py` modified +6/-8 (14 lines); hunks: -16,7 +16,10; -223,13 +226,8 @@ def mhc_shifted_post_pre(; symbols: mhc_shifted_post_pre, touching `mhc_shifted_post_pre`; `vllm/models/deepseek_v41/nvidia/model.py` modified +2/-1 (3 lines); hunks: -385,8 +385,9 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/ops/mega_mhc.py` modified +16/-0 (16 lines); hunks: -28,6 +28,22 @@ def is_mega_mhc_supported(hidden_size: int, hc_mult: int) ->...; symbols: is_mega_mhc_supported, can_use_mega_mhc, mhc_shifted_post_pre_deep_gemm
  - `vllm/models/deepseek_v41/nvidia/ops/mhc.py` modified +6/-8 (14 lines); hunks: -16,7 +16,10; -223,13 +226,8 @@ def mhc_shifted_post_pre(; symbols: mhc_shifted_post_pre
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +2/-1 (3 lines); hunks: -385,8 +385,9 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/ops/mega_mhc.py
@@ -28,6 +28,22 @@ def is_mega_mhc_supported(hidden_size: int, hc_mult: int) -> bool:
+def can_use_mega_mhc(
+    x: torch.Tensor,
+    residual: torch.Tensor,
+    pre_mix: torch.Tensor | None,
+    norm_weight: torch.Tensor | None,
+    capture_aux: bool,
diff -- vllm/models/deepseek_v41/nvidia/ops/mhc.py
@@ -16,7 +16,10 @@
-from .mega_mhc import is_mega_mhc_supported, mhc_shifted_post_pre_deep_gemm
+from .mega_mhc import (
+    can_use_mega_mhc,
+    mhc_shifted_post_pre_deep_gemm,
+)
@@ -223,13 +226,8 @@ def mhc_shifted_post_pre(
diff -- vllm/models/deepseek_v41/nvidia/model.py
@@ -385,8 +385,9 @@ def forward(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/ops/mega_mhc.py` modified +16/-0; `vllm/models/deepseek_v41/nvidia/ops/mhc.py` modified +6/-8; `vllm/models/deepseek_v41/nvidia/model.py` modified +2/-1
- Risk and verification: The diff ships test coverage in `tests/kernels/test_mhc_kernels.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57906 - [Bugfix][ROCm][DSv4.1] Disable SWA bounded replay on ROCm

- Link: https://github.com/vllm-project/vllm/pull/57906
- Status/date: merged / 2026-09-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/attention.py`; associated commits `04c1f4a40796`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +9/-0, 16 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/attention.py` modified +9/-0 (9 lines); hunks: -531,6 +531,15 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/models/deepseek_v41/attention.py` modified +9/-0 (9 lines); hunks: -531,6 +531,15 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/attention.py
@@ -531,6 +531,15 @@ def __init__(
+        if swa_bounded_replay and current_platform.is_rocm():
+            logger.warning_once(
+                "SWA bounded replay is off on ROCm (the sparse SWA metadata "
+                "builders forward replay_start, but the window clamp it relies "
+                "on lives in the FlashInfer and FlashMLA prefill kernels, so "
+                "the padded slots fault); the sliding-window cache takes part "
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/attention.py` modified +9/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/attention.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #57428 - [Kernel][DSV4.1] Fuse MXFP8 wo_b GEMM with sequence-parallel reduce-scatter

- Link: https://github.com/vllm-project/vllm/pull/57428
- Status/date: merged / 2026-09-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v4/nvidia/ops/o_proj.py`, `vllm/models/deepseek_v41/attention.py`, `vllm/models/deepseek_v41/nvidia/dspark.py`, `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py`, `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` and 7 files; associated commits `f92b78f6ef9c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 18 files, +1036/-623, 2293 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/kimi_k3/nvidia/model.py` modified +13/-44 (57 lines); hunks: -160,54 +160,23 @@ def maybe_init_gemm_rs_ar(vllm_config: VllmConfig, use_seq...; -276,7 +245,7 @@ def __init__(; symbols: maybe_init_gemm_rs_ar, __init__, forward, touching `maybe_init_gemm_rs_ar, __init__, forward`; `vllm/models/deepseek_v41/attention.py` modified +40/-0 (40 lines); hunks: -26,13 +26,15; -389,6 +391,9 @@ def __init__(; symbols: __init__, forward, bind_gemm_rs, _wo_b_proj, touching `__init__, forward, bind_gemm_rs`; `vllm/models/deepseek_v41/nvidia/model.py` modified +37/-1 (38 lines); hunks: -193,6 +193,30 @@ def _use_sequence_parallel(vllm_config: VllmConfig) -> bool:; -202,6 +226,7 @@ def __init__(; symbols: _use_sequence_parallel, maybe_init_gemm_rs, DeepseekV4DecoderLayer, __init__, touching `_use_sequence_parallel, maybe_init_gemm_rs, DeepseekV4DecoderLayer`; `vllm/models/deepseek_v4/nvidia/ops/o_proj.py` modified +6/-2 (8 lines); hunks: -1,5 +1,7; -31,7 +33,7 @@ def deep_gemm_fp8_o_proj(; symbols: deep_gemm_fp8_o_proj, touching `deep_gemm_fp8_o_proj`.
- Code diff details:
  - `vllm/models/kimi_k3/nvidia/model.py` modified +13/-44 (57 lines); hunks: -160,54 +160,23 @@ def maybe_init_gemm_rs_ar(vllm_config: VllmConfig, use_seq...; -276,7 +245,7 @@ def __init__(; symbols: maybe_init_gemm_rs_ar, __init__, forward
  - `vllm/models/deepseek_v41/attention.py` modified +40/-0 (40 lines); hunks: -26,13 +26,15; -389,6 +391,9 @@ def __init__(; symbols: __init__, forward, bind_gemm_rs, _wo_b_proj
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +37/-1 (38 lines); hunks: -193,6 +193,30 @@ def _use_sequence_parallel(vllm_config: VllmConfig) -> bool:; -202,6 +226,7 @@ def __init__(; symbols: _use_sequence_parallel, maybe_init_gemm_rs, DeepseekV4DecoderLayer, __init__
  - `vllm/models/deepseek_v4/nvidia/ops/o_proj.py` modified +6/-2 (8 lines); hunks: -1,5 +1,7; -31,7 +33,7 @@ def deep_gemm_fp8_o_proj(; symbols: deep_gemm_fp8_o_proj
  - `vllm/models/deepseek_v41/nvidia/dspark.py` modified +7/-0 (7 lines); hunks: -58,6 +58,7; -113,12 +114,18 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/models/kimi_k3/nvidia/model.py
@@ -160,54 +160,23 @@ def maybe_init_gemm_rs_ar(vllm_config: VllmConfig, use_sequence_parallel: bool)
-    enabled = envs.VLLM_KIMI_K3_GEMM_AR if all_reduce else envs.VLLM_KIMI_K3_GEMM_RS
+    enabled = envs.VLLM_KIMI_K3_GEMM_AR if all_reduce else envs.VLLM_ENABLE_GEMM_RS
-    parallel_config = vllm_config.parallel_config
-    tp_size = parallel_config.tensor_parallel_size
-    if parallel_config.use_ubatching:
-        reason = "ubatching is enabled"
diff -- vllm/models/deepseek_v41/attention.py
@@ -26,13 +26,15 @@
+from vllm.models.common.ops.sequence_parallel import sp_reduce_scatter
+    from vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar import GemmRsAr
@@ -389,6 +391,9 @@ def __init__(
+        # Set by ``bind_gemm_rs`` when the decoder layer runs sequence
+        # parallel and the fused GEMM + reduce-scatter kernel accepts wo_b.
+        self.gemm_rs: GemmRsAr | None = None
diff -- vllm/models/deepseek_v41/nvidia/model.py
@@ -193,6 +193,30 @@ def _use_sequence_parallel(vllm_config: VllmConfig) -> bool:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/kimi_k3/nvidia/model.py` modified +13/-44; `vllm/models/deepseek_v41/attention.py` modified +40/-0; `vllm/models/deepseek_v41/nvidia/model.py` modified +37/-1; `vllm/models/deepseek_v4/nvidia/ops/o_proj.py` modified +6/-2; `vllm/models/deepseek_v41/nvidia/dspark.py` modified +7/-0; `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` modified +2/-2
- Risk and verification: The diff ships test coverage in `tests/kernels/test_gemm_rs_ar.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57435 - [ROCm][DSv4.1][Perf] Fuse the inverse RoPE into the sparse decode reduce

- Link: https://github.com/vllm-project/vllm/pull/57435
- Status/date: merged / 2026-09-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/amd/rocm.py`; associated commits `ca831d1c5571`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +184/-13, 412 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/rocm.py` modified +22/-3 (25 lines); hunks: -37,6 +37,7; -673,6 +674,7 @@ def _o_proj(self, attn_out: torch.Tensor, positions: torch.T...; symbols: _o_proj, forward_mqa, _decode_topk_ragged, _forward_decode, touching `_o_proj, forward_mqa, _decode_topk_ragged`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/rocm.py` modified +22/-3 (25 lines); hunks: -37,6 +37,7; -673,6 +674,7 @@ def _o_proj(self, attn_out: torch.Tensor, positions: torch.T...; symbols: _o_proj, forward_mqa, _decode_topk_ragged, _forward_decode
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/rocm.py
@@ -37,6 +37,7 @@
+    rocm_inverse_rope_rows_,
@@ -673,6 +674,7 @@ def _o_proj(self, attn_out: torch.Tensor, positions: torch.Tensor) -> torch.Tens
+            inverse_rope=False,
@@ -747,15 +749,28 @@ def forward_mqa(
+        rotated = 0
-            self._forward_decode(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/rocm.py` modified +22/-3
- Risk and verification: The diff ships test coverage in `tests/kernels/attention/test_rocm_triton_attn_dsv4.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #58456 - [ROCm][DSv4.1][Perf] Emit MXFP8 from the sparse decode reduce and run wo_a as a grouped FP8 GEMM

- Link: https://github.com/vllm-project/vllm/pull/58456
- Status/date: merged / 2026-09-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/amd/rocm.py`; associated commits `721d0e5c112a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +664/-29, 957 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/rocm.py` modified +136/-22 (158 lines); hunks: -13,6 +13,8; -37,7 +39,9; symbols: _split_qkv_and_norm, _o_proj, _alloc_attn_out, touching `_split_qkv_and_norm, _o_proj, _alloc_attn_out`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/rocm.py` modified +136/-22 (158 lines); hunks: -13,6 +13,8; -37,7 +39,9; symbols: _split_qkv_and_norm, _o_proj, _alloc_attn_out
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/rocm.py
@@ -13,6 +13,8 @@
+from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
+from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
@@ -37,7 +39,9 @@
+    rocm_inverse_rope_mxfp8_rows,
+    rocm_mxfp8_wo_a_bmm,
@@ -663,7 +667,40 @@ def _split_qkv_and_norm(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/rocm.py` modified +136/-22
- Risk and verification: The diff ships test coverage in `tests/kernels/attention/test_rocm_triton_attn_dsv4.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57679 - [Perf][DSv4.1] Restore the fused query RMSNorm + MXFP8 quantization path

- Link: https://github.com/vllm-project/vllm/pull/57679
- Status/date: merged / 2026-09-25
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/common/ops/query_quant.py`; associated commits `609731e8f56c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +8/-3, 40 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/common/ops/query_quant.py` modified +8/-3 (11 lines); hunks: -3,7 +3,10; -102,6 +105,7 @@ def fused_q_kv_rmsnorm_quant(; symbols: fused_q_kv_rmsnorm_quant, can_fuse_query_quant, touching `fused_q_kv_rmsnorm_quant, can_fuse_query_quant`.
- Code diff details:
  - `vllm/models/deepseek_v41/common/ops/query_quant.py` modified +8/-3 (11 lines); hunks: -3,7 +3,10; -102,6 +105,7 @@ def fused_q_kv_rmsnorm_quant(; symbols: fused_q_kv_rmsnorm_quant, can_fuse_query_quant
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/common/ops/query_quant.py
@@ -3,7 +3,10 @@
-from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
+from vllm.model_executor.layers.fusion.quant_activation import (
+    QuantizedActivation,
+    get_input_quant_key,
+)
@@ -102,6 +105,7 @@ def fused_q_kv_rmsnorm_quant(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/common/ops/query_quant.py` modified +8/-3
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/common/ops/query_quant.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #57071 - [Bugfix][ROCm] AMD-Quark mixed-precision DeepSeek-V4.1 support

- Link: https://github.com/vllm-project/vllm/pull/57071
- Status/date: merged / 2026-09-26
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v4/quant_config.py`, `vllm/models/deepseek_v41/amd/model.py`, `vllm/models/deepseek_v41/amd/vl_model.py`, `vllm/models/deepseek_v41/quant_config.py`; associated commits `5840d95284fe`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +647/-102, 1009 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/vl_model.py` modified +26/-8 (34 lines); hunks: -79,20 +79,22 @@ class DeepseekV4VLImagePixelInputs(TensorSchema):; -131,6 +133,22 @@ class DeepseekV41ForCausalLM(; symbols: DeepseekV4VLImagePixelInputs, _make_deepseek_v4_vl_weights_mapper, DeepseekV41ForCausalLM, attributes, touching `DeepseekV4VLImagePixelInputs, _make_deepseek_v4_vl_weights_mapper, DeepseekV41ForCausalLM`; `vllm/models/deepseek_v41/quant_config.py` modified +9/-7 (16 lines); hunks: -139,15 +139,17 @@ def _is_quark_mxfp4_ocp(hf_quant_cfg: dict) -> bool:; symbols: _is_quark_mxfp4_ocp, override_quantization_method, touching `_is_quark_mxfp4_ocp, override_quantization_method`; `vllm/models/deepseek_v4/quant_config.py` modified +7/-7 (14 lines); hunks: -135,15 +135,15 @@ def _is_quark_mxfp4_ocp(hf_quant_cfg: dict) -> bool:; symbols: _is_quark_mxfp4_ocp, override_quantization_method, touching `_is_quark_mxfp4_ocp, override_quantization_method`; `vllm/models/deepseek_v41/amd/model.py` modified +10/-0 (10 lines); hunks: -895,6 +895,11 @@ def _make_deepseek_v4_weights_mapper(; -908,6 +913,11 @@ def _make_deepseek_v4_weights_mapper(; symbols: _make_deepseek_v4_weights_mapper, touching `_make_deepseek_v4_weights_mapper`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/vl_model.py` modified +26/-8 (34 lines); hunks: -79,20 +79,22 @@ class DeepseekV4VLImagePixelInputs(TensorSchema):; -131,6 +133,22 @@ class DeepseekV41ForCausalLM(; symbols: DeepseekV4VLImagePixelInputs, _make_deepseek_v4_vl_weights_mapper, DeepseekV41ForCausalLM, attributes
  - `vllm/models/deepseek_v41/quant_config.py` modified +9/-7 (16 lines); hunks: -139,15 +139,17 @@ def _is_quark_mxfp4_ocp(hf_quant_cfg: dict) -> bool:; symbols: _is_quark_mxfp4_ocp, override_quantization_method
  - `vllm/models/deepseek_v4/quant_config.py` modified +7/-7 (14 lines); hunks: -135,15 +135,15 @@ def _is_quark_mxfp4_ocp(hf_quant_cfg: dict) -> bool:; symbols: _is_quark_mxfp4_ocp, override_quantization_method
  - `vllm/models/deepseek_v41/amd/model.py` modified +10/-0 (10 lines); hunks: -895,6 +895,11 @@ def _make_deepseek_v4_weights_mapper(; -908,6 +913,11 @@ def _make_deepseek_v4_weights_mapper(; symbols: _make_deepseek_v4_weights_mapper
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/vl_model.py
@@ -79,20 +79,22 @@ class DeepseekV4VLImagePixelInputs(TensorSchema):
+_VL_PREFIX_MAPPING: dict[str, str | None] = {
+    "layers.": "language_model.model.layers.",
+    "embed.": "language_model.model.embed.",
+    "norm.": "language_model.model.norm.",
+    "hc_head": "language_model.model.hc_head",
+    "mtp.": "language_model.model.mtp.",
diff -- vllm/models/deepseek_v41/quant_config.py
@@ -139,15 +139,17 @@ def _is_quark_mxfp4_ocp(hf_quant_cfg: dict) -> bool:
+        # Quark checkpoints are always handled by QuarkConfig, which knows
+        # how to dispatch each per-layer scheme (MXFP4, MXFP8, etc.).
+        # ``from_config`` below rewrites the config into a single global FP8
+        # scheme, which would discard per-layer specs — so never claim Quark.
+        if isinstance(hf_quant_cfg, dict) and (
+            hf_quant_cfg.get("quant_method") == "quark"
diff -- vllm/models/deepseek_v4/quant_config.py
@@ -135,15 +135,15 @@ def _is_quark_mxfp4_ocp(hf_quant_cfg: dict) -> bool:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/vl_model.py` modified +26/-8; `vllm/models/deepseek_v41/quant_config.py` modified +9/-7; `vllm/models/deepseek_v4/quant_config.py` modified +7/-7; `vllm/models/deepseek_v41/amd/model.py` modified +10/-0
- Risk and verification: The diff ships test coverage in `tests/quantization/test_fp8.py`, `tests/quantization/test_quark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #58316 - [Bugfix][Frontend][Rust Frontend] Update DeepSeek V4.1 Flash reasoning effort mappings

- Link: https://github.com/vllm-project/vllm/pull/58316
- Status/date: merged / 2026-09-26
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tokenizers_/fixtures/deepseek_v41/test_output_1.txt`, `tests/tokenizers_/fixtures/deepseek_v41/test_output_2.txt`, `tests/tokenizers_/test_deepseek_v41.py`, `vllm/tokenizers/deepseek_v41_encoding.py`; associated commits `ddd6fbca148a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +20/-20, 119 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tokenizers_/test_deepseek_v41.py` modified +4/-4 (8 lines); hunks: -35,9 +35,9 @@ def test_reference_encoder_fixtures(case_id):; -138,7 +138,7 @@ def test_top_level_effort_overrides_template_effort():; symbols: test_reference_encoder_fixtures, test_top_level_effort_overrides_template_effort, test_encode_uses_one_bos_and_forwards_truncation, touching `test_reference_encoder_fixtures, test_top_level_effort_overrides_template_effort, test_encode_uses_one_bos_and_forwards_truncation`; `vllm/tokenizers/deepseek_v41_encoding.py` modified +2/-2 (4 lines); hunks: -181,8 +181,8 @@ def sort_tool_results_by_call_order(; symbols: sort_tool_results_by_call_order, touching `sort_tool_results_by_call_order`; `tests/tokenizers_/fixtures/deepseek_v41/test_output_1.txt` modified +1/-1 (2 lines); hunks: -1,4 +1,4; `tests/tokenizers_/fixtures/deepseek_v41/test_output_2.txt` modified +1/-1 (2 lines); hunks: -1,3 +1,3.
- Code diff details:
  - `tests/tokenizers_/test_deepseek_v41.py` modified +4/-4 (8 lines); hunks: -35,9 +35,9 @@ def test_reference_encoder_fixtures(case_id):; -138,7 +138,7 @@ def test_top_level_effort_overrides_template_effort():; symbols: test_reference_encoder_fixtures, test_top_level_effort_overrides_template_effort, test_encode_uses_one_bos_and_forwards_truncation
  - `vllm/tokenizers/deepseek_v41_encoding.py` modified +2/-2 (4 lines); hunks: -181,8 +181,8 @@ def sort_tool_results_by_call_order(; symbols: sort_tool_results_by_call_order
  - `tests/tokenizers_/fixtures/deepseek_v41/test_output_1.txt` modified +1/-1 (2 lines); hunks: -1,4 +1,4
  - `tests/tokenizers_/fixtures/deepseek_v41/test_output_2.txt` modified +1/-1 (2 lines); hunks: -1,3 +1,3
  - `rust/src/chat/src/renderer/deepseek_v41/fixtures/test_output_1.txt` modified +1/-1 (2 lines); hunks: -1,4 +1,4
- Key code excerpts:

```diff
diff -- tests/tokenizers_/test_deepseek_v41.py
@@ -35,9 +35,9 @@ def test_reference_encoder_fixtures(case_id):
-        (None, 50),
-        ("low", 25),
-        ("high", 50),
+        (None, 75),
+        ("low", 50),
+        ("high", 75),
diff -- vllm/tokenizers/deepseek_v41_encoding.py
@@ -181,8 +181,8 @@ def sort_tool_results_by_call_order(
-    "low": 25,
-    "high": 50,
+    "low": 50,
+    "high": 75,
diff -- tests/tokenizers_/fixtures/deepseek_v41/test_output_1.txt
@@ -1,4 +1,4 @@
-<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 50 (range 1-100, the higher the value, the more thorough the reasoning)
+<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)
```

- Extracted files (not manually reviewed):
  - tests: `tests/tokenizers_/test_deepseek_v41.py` modified +4/-4; `tests/tokenizers_/fixtures/deepseek_v41/test_output_1.txt` modified +1/-1; `tests/tokenizers_/fixtures/deepseek_v41/test_output_2.txt` modified +1/-1
  - runtime: `vllm/tokenizers/deepseek_v41_encoding.py` modified +2/-2
  - other: `rust/src/chat/src/renderer/deepseek_v41/fixtures/test_output_1.txt` modified +1/-1; `rust/src/chat/src/renderer/deepseek_v41/fixtures/test_output_2.txt` modified +1/-1
- Risk and verification: The diff ships test coverage in `tests/tokenizers_/fixtures/deepseek_v41/test_output_1.txt`, `tests/tokenizers_/fixtures/deepseek_v41/test_output_2.txt`, `tests/tokenizers_/test_deepseek_v41.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #58499 - [Bugfix][DSV4.1] Avoid host sync in ViT CUDA graph replay metadata

- Link: https://github.com/vllm-project/vllm/pull/58499
- Status/date: merged / 2026-09-26
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v4/common/vision.py`, `vllm/models/deepseek_v41/common/vl_cudagraph.py`; associated commits `7d8c5fe9a95d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +24/-15, 92 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/common/vl_cudagraph.py` modified +14/-8 (22 lines); hunks: -25,6 +25,7; -370,18 +371,23 @@ def postprocess_encoder_output(; symbols: postprocess_encoder_output, touching `postprocess_encoder_output`; `vllm/models/deepseek_v4/common/vision.py` modified +10/-7 (17 lines); hunks: -38,6 +38,7; -219,8 +220,8 @@ def forward(; symbols: _compute_vision_cos_sin, forward, build_packed_vit_metadata, build_packed_merge_metadata, touching `_compute_vision_cos_sin, forward, build_packed_vit_metadata`.
- Code diff details:
  - `vllm/models/deepseek_v41/common/vl_cudagraph.py` modified +14/-8 (22 lines); hunks: -25,6 +25,7; -370,18 +371,23 @@ def postprocess_encoder_output(; symbols: postprocess_encoder_output
  - `vllm/models/deepseek_v4/common/vision.py` modified +10/-7 (17 lines); hunks: -38,6 +38,7; -219,8 +220,8 @@ def forward(; symbols: _compute_vision_cos_sin, forward, build_packed_vit_metadata, build_packed_merge_metadata
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/common/vl_cudagraph.py
@@ -25,6 +25,7 @@
+from vllm.utils.torch_utils import async_tensor_h2d
@@ -370,18 +371,23 @@ def postprocess_encoder_output(
-        types = batch_mm_kwargs["types"].to(aligner_out.device)
+        types = batch_mm_kwargs["types"]
-        # Batched span assembly: one masked fill per role across all items.
-        dtype = aligner_out.dtype
diff -- vllm/models/deepseek_v4/common/vision.py
@@ -38,6 +38,7 @@
+from vllm.utils.torch_utils import async_tensor_h2d
@@ -219,8 +220,8 @@ def forward(
-        cos = cos.to(device=x.device)
-        sin = sin.to(device=x.device)
+        cos = async_tensor_h2d(cos, x.device)
+        sin = async_tensor_h2d(sin, x.device)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/common/vl_cudagraph.py` modified +14/-8; `vllm/models/deepseek_v4/common/vision.py` modified +10/-7
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v4/common/vision.py`, `vllm/models/deepseek_v41/common/vl_cudagraph.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #58586 - [Kernel][DSV4.1] Fuse MoE finalize into the TP all-reduce + mHC boundary

- Link: https://github.com/vllm-project/vllm/pull/58586
- Status/date: merged / 2026-09-26
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/nvidia/model.py`, `vllm/models/deepseek_v41/nvidia/ops/cute_dsl/__init__.py`, `vllm/models/deepseek_v41/nvidia/ops/cute_dsl/all_reduce_mhc.py`, `vllm/models/deepseek_v41/nvidia/ops/cute_dsl/primitives.py`, `vllm/models/deepseek_v41/nvidia/ops/mhc.py`; associated commits `77871126f9b6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +1807/-309, 2312 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/ops/cute_dsl/all_reduce_mhc.py` added +1134/-0 (1134 lines); hunks: -0,0 +1,1134; symbols: _group_leader_block_sum, _SharedOnlyPublishDeviceKernel, __init__, __call__, touching `_group_leader_block_sum, _SharedOnlyPublishDeviceKernel, __init__`; `vllm/models/deepseek_v41/nvidia/ops/cute_dsl/primitives.py` added +396/-0 (396 lines); hunks: -0,0 +1,396; symbols: _asm, load_global_u32x4, load_global_u32x2, load_global_bf16_as_f32, touching `_asm, load_global_u32x4, load_global_u32x2`; `vllm/models/deepseek_v41/nvidia/ops/mhc.py` modified +73/-18 (91 lines); hunks: -9,10 +9,15; -24,9 +29,17; symbols: supports_mhc_overlap, supports_mhc_all_reduce, init_mhc_all_reduce, mhc_pre_delayed_overlap, touching `supports_mhc_overlap, supports_mhc_all_reduce, init_mhc_all_reduce`; `vllm/models/deepseek_v41/nvidia/model.py` modified +76/-4 (80 lines); hunks: -33,6 +33,14; -94,6 +102,7; symbols: __init__, defer_finalize, defers_finalize, forward_unfinalized, touching `__init__, defer_finalize, defers_finalize`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/ops/cute_dsl/all_reduce_mhc.py` added +1134/-0 (1134 lines); hunks: -0,0 +1,1134; symbols: _group_leader_block_sum, _SharedOnlyPublishDeviceKernel, __init__, __call__
  - `vllm/models/deepseek_v41/nvidia/ops/cute_dsl/primitives.py` added +396/-0 (396 lines); hunks: -0,0 +1,396; symbols: _asm, load_global_u32x4, load_global_u32x2, load_global_bf16_as_f32
  - `vllm/models/deepseek_v41/nvidia/ops/mhc.py` modified +73/-18 (91 lines); hunks: -9,10 +9,15; -24,9 +29,17; symbols: supports_mhc_overlap, supports_mhc_all_reduce, init_mhc_all_reduce, mhc_pre_delayed_overlap
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +76/-4 (80 lines); hunks: -33,6 +33,14; -94,6 +102,7; symbols: __init__, defer_finalize, defers_finalize, forward_unfinalized
  - `vllm/models/deepseek_v41/nvidia/ops/cute_dsl/__init__.py` added +8/-0 (8 lines); hunks: -0,0 +1,8
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/ops/cute_dsl/all_reduce_mhc.py
@@ -0,0 +1,1134 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# Adapted from FlashInfer's low-latency MNNVL CuTe DSL all-reduce
+# (flashinfer/comm/mnnvl_cutedsl/kernel_ll, flashinfer-ai/flashinfer@139af6f6).
+"""Lamport all-reduce fused with DSV4.1's mHC post, collapse and RMSNorm.
+FlashInfer's LL kernels, copied: a publish kernel (or its MoE finalize
diff -- vllm/models/deepseek_v41/nvidia/ops/cute_dsl/primitives.py
@@ -0,0 +1,396 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# Adapted from FlashInfer's flashinfer/comm/mnnvl_cutedsl/cute_dsl_primitives.py
+# and runtime.py (flashinfer-ai/flashinfer@139af6f6).
+"""PTX building blocks and launch helpers for the DSV4.1 LL all-reduce."""
+import cuda.bindings.driver as cuda
diff -- vllm/models/deepseek_v41/nvidia/ops/mhc.py
@@ -9,10 +9,15 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/ops/cute_dsl/all_reduce_mhc.py` added +1134/-0; `vllm/models/deepseek_v41/nvidia/ops/cute_dsl/primitives.py` added +396/-0; `vllm/models/deepseek_v41/nvidia/ops/mhc.py` modified +73/-18; `vllm/models/deepseek_v41/nvidia/model.py` modified +76/-4; `vllm/models/deepseek_v41/nvidia/ops/cute_dsl/__init__.py` added +8/-0
- Risk and verification: The diff ships test coverage in `tests/distributed/test_custom_all_reduce.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #58678 - [Perf][DSv4.1] Shard the Engram wkv projection across TP ranks

- Link: https://github.com/vllm-project/vllm/pull/58678
- Status/date: merged / 2026-09-26
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/common/engram.py`; associated commits `4bb804cc5bf0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +7/-3, 37 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/common/engram.py` modified +6/-2 (8 lines); hunks: -47,7 +47,7; -923,13 +923,17 @@ def __init__(; symbols: __init__, touching `__init__`; `tests/kernels/test_engram.py` modified +1/-1 (2 lines); hunks: -827,7 +827,7 @@ def test_engram_constructor_honors_offload(monkeypatch, back...; symbols: test_engram_constructor_honors_offload, touching `test_engram_constructor_honors_offload`.
- Code diff details:
  - `vllm/models/deepseek_v41/common/engram.py` modified +6/-2 (8 lines); hunks: -47,7 +47,7; -923,13 +923,17 @@ def __init__(; symbols: __init__
  - `tests/kernels/test_engram.py` modified +1/-1 (2 lines); hunks: -827,7 +827,7 @@ def test_engram_constructor_honors_offload(monkeypatch, back...; symbols: test_engram_constructor_honors_offload
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/common/engram.py
@@ -47,7 +47,7 @@
-from vllm.model_executor.layers.linear import ReplicatedLinear
+from vllm.model_executor.layers.linear import ColumnParallelLinear
@@ -923,13 +923,17 @@ def __init__(
-        self.wkv = ReplicatedLinear(
+        # Without sequence parallelism every TP rank holds every token, so
+        # shard the output columns instead of replicating the projection.
diff -- tests/kernels/test_engram.py
@@ -827,7 +827,7 @@ def test_engram_constructor_honors_offload(monkeypatch, backend, cpu_offload):
-        engram_ops, "ReplicatedLinear", lambda *a, **k: torch.nn.Identity()
+        engram_ops, "ColumnParallelLinear", lambda *a, **k: torch.nn.Identity()
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/common/engram.py` modified +6/-2
  - tests: `tests/kernels/test_engram.py` modified +1/-1
- Risk and verification: The diff ships test coverage in `tests/kernels/test_engram.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57407 - [ROCm][Perf] Enable layer-aware CSA2 multi-stream overlap for DeepSeek-V4.1-Flash

- Link: https://github.com/vllm-project/vllm/pull/57407
- Status/date: merged / 2026-09-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/amd/rocm.py`, `vllm/models/deepseek_v41/attention.py`; associated commits `44af287ebe38`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +496/-20, 592 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/rocm.py` modified +189/-0 (189 lines); hunks: -29,6 +29,7; -529,6 +530,9 @@ def __init__(self, *args, **kwargs):; symbols: __init__, get_padded_num_q_heads, _fused_wqa_wkv_gemm, _run_parallel_input_projections, touching `__init__, get_padded_num_q_heads, _fused_wqa_wkv_gemm`; `vllm/models/deepseek_v41/attention.py` modified +32/-18 (50 lines); hunks: -478,7 +478,6 @@ def __init__(; -1381,6 +1380,37 @@ def _produce_k(; symbols: __init__, _produce_k, forward_q, forward, touching `__init__, _produce_k, forward_q`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/rocm.py` modified +189/-0 (189 lines); hunks: -29,6 +29,7; -529,6 +530,9 @@ def __init__(self, *args, **kwargs):; symbols: __init__, get_padded_num_q_heads, _fused_wqa_wkv_gemm, _run_parallel_input_projections
  - `vllm/models/deepseek_v41/attention.py` modified +32/-18 (50 lines); hunks: -478,7 +478,6 @@ def __init__(; -1381,6 +1380,37 @@ def _produce_k(; symbols: __init__, _produce_k, forward_q, forward
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/rocm.py
@@ -29,6 +29,7 @@
+from vllm.utils.multi_stream_utils import execute_in_parallel
@@ -529,6 +530,9 @@ def __init__(self, *args, **kwargs):
+        if self.compressor is None and self.indexer is None:
+            # Dense layers have nothing to overlap; keep the base serial path.
+            self.aux_stream_list = None
@@ -600,8 +604,193 @@ def _fused_wqa_wkv_gemm(self, hidden_states: torch.Tensor) -> torch.Tensor:
diff -- vllm/models/deepseek_v41/attention.py
@@ -478,7 +478,6 @@ def __init__(
-        # Will be None on ROCm for now.
@@ -1381,6 +1380,37 @@ def _produce_k(
+    def forward_q(
+        self,
+        qr: torch.Tensor | QuantizedActivation,
+        qr_scale: torch.Tensor | None,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/rocm.py` modified +189/-0; `vllm/models/deepseek_v41/attention.py` modified +32/-18
- Risk and verification: The diff ships test coverage in `tests/kernels/test_compressor_kv_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #58634 - [Perf][DSv4.1] Fuse small-batch WO-A with inverse RoPE and MXFP8 quant on SM100/SM103

- Link: https://github.com/vllm-project/vllm/pull/58634
- Status/date: merged / 2026-09-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/attention.py`, `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py`, `vllm/models/deepseek_v41/nvidia/flashmla.py`, `vllm/models/deepseek_v41/nvidia/ops/fused_wo_a.py`, `vllm/models/deepseek_v41/nvidia/ops/o_proj.py`; associated commits `a9eafde59cbd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +759/-55, 899 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/ops/fused_wo_a.py` added +599/-0 (599 lines); hunks: -0,0 +1,599; symbols: _ue8m0_rp, _rope_fma, _scale, FusedWoAKernel, touching `_ue8m0_rp, _rope_fma, _scale`; `vllm/models/deepseek_v41/nvidia/ops/o_proj.py` added +95/-0 (95 lines); hunks: -0,0 +1,95; symbols: _fused_wo_a_max_tokens, _can_fuse_wo_a, register_dsv41_o_proj_warmup, dsv41_o_proj, touching `_fused_wo_a_max_tokens, _can_fuse_wo_a, register_dsv41_o_proj_warmup`; `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` modified +8/-34 (42 lines); hunks: -9,15 +9,16; -242,27 +243,14 @@ def get_padded_num_q_heads(cls, num_heads: int) -> int:; symbols: get_padded_num_q_heads, _o_proj, __init__, touching `get_padded_num_q_heads, _o_proj, __init__`; `vllm/models/deepseek_v41/nvidia/flashmla.py` modified +7/-19 (26 lines); hunks: -6,16 +6,17; -57,23 +58,10 @@ def __init__(self, *args, **kwargs) -> None:; symbols: __init__, _o_proj, get_padded_num_q_heads, touching `__init__, _o_proj, get_padded_num_q_heads`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/ops/fused_wo_a.py` added +599/-0 (599 lines); hunks: -0,0 +1,599; symbols: _ue8m0_rp, _rope_fma, _scale, FusedWoAKernel
  - `vllm/models/deepseek_v41/nvidia/ops/o_proj.py` added +95/-0 (95 lines); hunks: -0,0 +1,95; symbols: _fused_wo_a_max_tokens, _can_fuse_wo_a, register_dsv41_o_proj_warmup, dsv41_o_proj
  - `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` modified +8/-34 (42 lines); hunks: -9,15 +9,16; -242,27 +243,14 @@ def get_padded_num_q_heads(cls, num_heads: int) -> int:; symbols: get_padded_num_q_heads, _o_proj, __init__
  - `vllm/models/deepseek_v41/nvidia/flashmla.py` modified +7/-19 (26 lines); hunks: -6,16 +6,17; -57,23 +58,10 @@ def __init__(self, *args, **kwargs) -> None:; symbols: __init__, _o_proj, get_padded_num_q_heads
  - `vllm/models/deepseek_v41/attention.py` modified +2/-2 (4 lines); hunks: -697,7 +697,7 @@ def bind_gemm_rs(self) -> None:; -707,7 +707,7 @@ def _wo_b_proj(self, z: torch.Tensor) -> torch.Tensor:; symbols: bind_gemm_rs, _wo_b_proj
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/ops/fused_wo_a.py
@@ -0,0 +1,599 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""DSV4.1 small-batch MXFP8 WO-A with inverse RoPE and quantization."""
+from dataclasses import dataclass
+from typing import Any
+import cutlass
diff -- vllm/models/deepseek_v41/nvidia/ops/o_proj.py
@@ -0,0 +1,95 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""DSV4.1 output projection with a small-batch SM100/SM103 fusion."""
+import torch
+from torch import nn
+from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
diff -- vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py
@@ -9,15 +9,16 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/ops/fused_wo_a.py` added +599/-0; `vllm/models/deepseek_v41/nvidia/ops/o_proj.py` added +95/-0; `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` modified +8/-34; `vllm/models/deepseek_v41/nvidia/flashmla.py` modified +7/-19; `vllm/models/deepseek_v41/attention.py` modified +2/-2
- Risk and verification: The diff ships test coverage in `tests/kernels/test_fused_inv_rope_fp8_quant.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #58983 - [ROCm][Refactor] Move DeepSeek-V4/V4.1 multi-stream overlap gate to ROCm platform

- Link: https://github.com/vllm-project/vllm/pull/58983
- Status/date: merged / 2026-09-28
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v4/amd/rocm.py`, `vllm/models/deepseek_v41/amd/rocm.py`; associated commits `7ba3df63cbe2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +40/-37, 126 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v4/amd/rocm.py` modified +6/-19 (25 lines); hunks: -649,23 +649,6 @@ def __init__(self, *args, **kwargs):; -709,7 +692,9 @@ def forward(; symbols: __init__, _enable_multi_stream_overlap, _run_sequential_pipeline, forward, touching `__init__, _enable_multi_stream_overlap, _run_sequential_pipeline`; `vllm/models/deepseek_v41/amd/rocm.py` modified +3/-18 (21 lines); hunks: -615,23 +615,6 @@ def _run_parallel_input_projections(; -641,7 +624,9 @@ def forward(; symbols: _run_parallel_input_projections, _enable_multi_stream_overlap, forward, touching `_run_parallel_input_projections, _enable_multi_stream_overlap, forward`; `vllm/platforms/rocm.py` modified +21/-0 (21 lines); hunks: -1106,6 +1106,27 @@ def opaque_attention_op(cls) -> bool:; symbols: opaque_attention_op, is_navi, enable_multi_stream_overlap, get_static_graph_wrapper_cls, touching `opaque_attention_op, is_navi, enable_multi_stream_overlap`.
- Code diff details:
  - `vllm/models/deepseek_v4/amd/rocm.py` modified +6/-19 (25 lines); hunks: -649,23 +649,6 @@ def __init__(self, *args, **kwargs):; -709,7 +692,9 @@ def forward(; symbols: __init__, _enable_multi_stream_overlap, _run_sequential_pipeline, forward
  - `vllm/models/deepseek_v41/amd/rocm.py` modified +3/-18 (21 lines); hunks: -615,23 +615,6 @@ def _run_parallel_input_projections(; -641,7 +624,9 @@ def forward(; symbols: _run_parallel_input_projections, _enable_multi_stream_overlap, forward
  - `vllm/platforms/rocm.py` modified +21/-0 (21 lines); hunks: -1106,6 +1106,27 @@ def opaque_attention_op(cls) -> bool:; symbols: opaque_attention_op, is_navi, enable_multi_stream_overlap, get_static_graph_wrapper_cls
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v4/amd/rocm.py
@@ -649,23 +649,6 @@ def __init__(self, *args, **kwargs):
-    def _enable_multi_stream_overlap(self) -> bool:
-        """ROCm multi-stream gates: streams and capture region.
-        Dict metadata marks piecewise cudagraph, whose eager breaks rebuild
-        the attention inputs on the owning stream. Forking side streams
-        there would rely on runtime HIP event sync, which is unreliable in
-        this overlap on ROCm (event waits can hang), so multi-stream only
diff -- vllm/models/deepseek_v41/amd/rocm.py
@@ -615,23 +615,6 @@ def _run_parallel_input_projections(
-    def _enable_multi_stream_overlap(self) -> bool:
-        """ROCm multi-stream gates: streams and capture region.
-        Dict metadata marks piecewise cudagraph, whose eager breaks rebuild
-        the attention inputs on the owning stream. Forking side streams
-        there would rely on runtime HIP event sync, which is unreliable in
-        this overlap on ROCm (event waits can hang), so multi-stream only
diff -- vllm/platforms/rocm.py
@@ -1106,6 +1106,27 @@ def opaque_attention_op(cls) -> bool:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v4/amd/rocm.py` modified +6/-19; `vllm/models/deepseek_v41/amd/rocm.py` modified +3/-18; `vllm/platforms/rocm.py` modified +21/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v4/amd/rocm.py`, `vllm/models/deepseek_v41/amd/rocm.py`, `vllm/platforms/interface.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #57898 - [Bugfix] Profile maximum DeepSeek V4.1 vision features

- Link: https://github.com/vllm-project/vllm/pull/57898
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/common/mm_preprocess.py`; associated commits `ac7f3e11ea88`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +21/-8, 37 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/common/mm_preprocess.py` modified +21/-8 (29 lines); hunks: -275,15 +275,28 @@ def get_image_size_with_most_features(self) -> ImageSize:; symbols: get_image_size_with_most_features, DeepseekV4VLDummyInputsBuilder, touching `get_image_size_with_most_features, DeepseekV4VLDummyInputsBuilder`.
- Code diff details:
  - `vllm/models/deepseek_v41/common/mm_preprocess.py` modified +21/-8 (29 lines); hunks: -275,15 +275,28 @@ def get_image_size_with_most_features(self) -> ImageSize:; symbols: get_image_size_with_most_features, DeepseekV4VLDummyInputsBuilder
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/common/mm_preprocess.py
@@ -275,15 +275,28 @@ def get_image_size_with_most_features(self) -> ImageSize:
-        # A square maximizes the ViT patch count (area) within the token
-        # budget; solve the budget-derived size directly to keep the dummy
-        # image small.
-        side = budget * patch_size * downsample_ratio
-        best_h, best_w = solve_resize_ratio(
-            side, side, patch_size, downsample_ratio, budget
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/common/mm_preprocess.py` modified +21/-8
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/common/mm_preprocess.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #58132 - [Model] Decoder-side SWA bounded replay for DeepSeek-V4.1

- Link: https://github.com/vllm-project/vllm/pull/58132
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v41_decoder_replay_layers.py`, `tests/models/test_deepseek_v41_replay_batch.py`, `vllm/models/deepseek_v41/decoder_replay_layers.py`, `vllm/models/deepseek_v41/nvidia/model.py`, `vllm/models/deepseek_v41/nvidia/model_state.py` and 6 files; associated commits `4b2e1cfa7b80`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +1001/-60, 1223 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/model_state.py` modified +321/-2 (323 lines); hunks: -1,17 +1,24; -81,6 +88,61 @@ def _pad_replayed_slots_kernel(; symbols: _pad_replayed_slots_kernel, _gather_replay_batch_kernel, ReplayAttnMetadata, DeepseekV41ModelState, touching `_pad_replayed_slots_kernel, _gather_replay_batch_kernel, ReplayAttnMetadata`; `vllm/models/deepseek_v41/nvidia/model.py` modified +222/-40 (262 lines); hunks: -83,6 +83,7; -741,6 +742,35 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, forward, _mega_gate_metadata, _run_layers, touching `__init__, forward, _mega_gate_metadata`; `tests/models/test_deepseek_v41_replay_batch.py` added +259/-0 (259 lines); hunks: -0,0 +1,259; symbols: state, prepare_attn, _input_batch, _slot_mappings, touching `state, prepare_attn, _input_batch`; `tests/models/test_deepseek_v41_decoder_replay_layers.py` added +104/-0 (104 lines); hunks: -0,0 +1,104; symbols: _context, _set_replay_batch, _states, test_run_gathers_states_and_realigns_shared_indexer_buffers, touching `_context, _set_replay_batch, _states`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/model_state.py` modified +321/-2 (323 lines); hunks: -1,17 +1,24; -81,6 +88,61 @@ def _pad_replayed_slots_kernel(; symbols: _pad_replayed_slots_kernel, _gather_replay_batch_kernel, ReplayAttnMetadata, DeepseekV41ModelState
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +222/-40 (262 lines); hunks: -83,6 +83,7; -741,6 +742,35 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, forward, _mega_gate_metadata, _run_layers
  - `tests/models/test_deepseek_v41_replay_batch.py` added +259/-0 (259 lines); hunks: -0,0 +1,259; symbols: state, prepare_attn, _input_batch, _slot_mappings
  - `tests/models/test_deepseek_v41_decoder_replay_layers.py` added +104/-0 (104 lines); hunks: -0,0 +1,104; symbols: _context, _set_replay_batch, _states, test_run_gathers_states_and_realigns_shared_indexer_buffers
  - `vllm/models/deepseek_v41/decoder_replay_layers.py` added +67/-0 (67 lines); hunks: -0,0 +1,67; symbols: DecoderReplayLayers, __init__, __call__
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/model_state.py
@@ -1,17 +1,24 @@
+from dataclasses import replace
+import torch.distributed as dist
+from vllm.distributed.parallel_state import get_dp_group
+from vllm.forward_context import DPMetadata, create_forward_context
+from vllm.models.deepseek_v41.decoder_replay_layers import DecoderReplayLayers
+from vllm.v1.worker.dp_utils import should_skip_dp_coordination
diff -- vllm/models/deepseek_v41/nvidia/model.py
@@ -83,6 +83,7 @@
+from vllm.models.deepseek_v41.decoder_replay_layers import DecoderReplayLayers
@@ -741,6 +742,35 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+        # Decoder-side SWA bounded replay: in eager prefill steps the layers past
+        # the last KV source run on each request's trailing window only
+        # (decoder_replay_layers.py).
+        self.decoder_replay_layers: DecoderReplayLayers | None = None
diff -- tests/models/test_deepseek_v41_replay_batch.py
@@ -0,0 +1,259 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/model_state.py` modified +321/-2; `vllm/models/deepseek_v41/nvidia/model.py` modified +222/-40; `vllm/models/deepseek_v41/decoder_replay_layers.py` added +67/-0; `vllm/models/deepseek_v41/nvidia/vl_model.py` modified +5/-0
  - tests: `tests/models/test_deepseek_v41_replay_batch.py` added +259/-0; `tests/models/test_deepseek_v41_decoder_replay_layers.py` added +104/-0
- Risk and verification: The diff ships test coverage in `tests/distributed/test_engram_dp_shard.py`, `tests/models/test_deepseek_v41_decoder_replay_layers.py`, `tests/models/test_deepseek_v41_replay_batch.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #58655 - [ROCm][DSv4.1][Perf] Run the delayed mHC seams through aiter's fused Triton kernel

- Link: https://github.com/vllm-project/vllm/pull/58655
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/amd/model.py`; associated commits `0af34418e99b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +324/-16, 473 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/model.py` modified +29/-4 (33 lines); hunks: -22,7 +22,11; -251,6 +255,10 @@ def __init__(; symbols: __init__, _hc_collapse, forward, touching `__init__, _hc_collapse, forward`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/model.py` modified +29/-4 (33 lines); hunks: -22,7 +22,11; -251,6 +255,10 @@ def __init__(; symbols: __init__, _hc_collapse, forward
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/model.py
@@ -22,7 +22,11 @@
-from vllm.model_executor.layers.mhc import MHCPostOp, MHCPreDelayedOp
+from vllm.model_executor.layers.mhc import (
+    HAS_AITER_MHC_FUSED_POST_PRE_DELAYED_RMS_NORM,
+    MHCPostOp,
+    MHCPreDelayedOp,
+)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/model.py` modified +29/-4
- Risk and verification: The diff ships test coverage in `tests/kernels/mhc/test_mhc_kernels.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #58671 - [ROCm][DSv4.1] Paged MXFP4 sparse indexer on aiter's MQA-logits kernel

- Link: https://github.com/vllm-project/vllm/pull/58671
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/amd/rocm.py`, `vllm/models/deepseek_v41/attention.py`; associated commits `63b9931b7399`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +2276/-9, 2437 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/rocm.py` modified +149/-1 (150 lines); hunks: -2,8 +2,9; -15,8 +16,14; symbols: build, _aiter_indexer_cache_ops, rocm_mxfp4_indexer_k_store, rocm_mxfp4_indexer_q_quant, touching `build, _aiter_indexer_cache_ops, rocm_mxfp4_indexer_k_store`; `vllm/models/deepseek_v41/attention.py` modified +34/-6 (40 lines); hunks: -35,6 +35,9; -261,6 +264,13 @@ def _uses_fp8_ds_mla_layout(self) -> bool:; symbols: _uses_fp8_ds_mla_layout, _indexer_cls, __init__, touching `_uses_fp8_ds_mla_layout, _indexer_cls, __init__`; `vllm/config/attention.py` modified +4/-1 (5 lines); hunks: -93,7 +93,10 @@ class AttentionConfig:; symbols: AttentionConfig, GPU, touching `AttentionConfig, GPU`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/rocm.py` modified +149/-1 (150 lines); hunks: -2,8 +2,9; -15,8 +16,14; symbols: build, _aiter_indexer_cache_ops, rocm_mxfp4_indexer_k_store, rocm_mxfp4_indexer_q_quant
  - `vllm/models/deepseek_v41/attention.py` modified +34/-6 (40 lines); hunks: -35,6 +35,9; -261,6 +264,13 @@ def _uses_fp8_ds_mla_layout(self) -> bool:; symbols: _uses_fp8_ds_mla_layout, _indexer_cls, __init__
  - `vllm/config/attention.py` modified +4/-1 (5 lines); hunks: -93,7 +93,10 @@ class AttentionConfig:; symbols: AttentionConfig, GPU
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/rocm.py
@@ -2,8 +2,9 @@
+from collections.abc import Callable
-from typing import cast
+from typing import Any, cast
@@ -15,8 +16,14 @@
+from vllm.model_executor.layers.rocm_paged_mxfp4_indexer import (
+    RocmSparseAttnIndexer,
diff -- vllm/models/deepseek_v41/attention.py
@@ -35,6 +35,9 @@
+    from vllm.model_executor.layers.rocm_paged_mxfp4_indexer import (
+        RocmSparseMQAIndexer,
+    )
@@ -261,6 +264,13 @@ def _uses_fp8_ds_mla_layout(self) -> bool:
+    def _indexer_cls(
+        self, k_cache: "DeepseekV4IndexerCache | None"
diff -- vllm/config/attention.py
@@ -93,7 +93,10 @@ class AttentionConfig:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/rocm.py` modified +149/-1; `vllm/models/deepseek_v41/attention.py` modified +34/-6; `vllm/config/attention.py` modified +4/-1
- Risk and verification: The diff ships test coverage in `tests/kernels/attention/test_rocm_paged_mxfp4_indexer.py`, `tests/v1/attention/test_rocm_paged_mxfp4_indexer_plan.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #59119 - [DSv4.1] Avoid runtime recompiles of _ring_slot_mapping_kernel

- Link: https://github.com/vllm-project/vllm/pull/59119
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/compressor.py`; associated commits `30f5c01d4ebb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-1, 9 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/compressor.py` modified +1/-1 (2 lines); hunks: -57,7 +57,7 @@ class CompressorMetadata:; symbols: CompressorMetadata, _ring_slot_mapping_kernel, touching `CompressorMetadata, _ring_slot_mapping_kernel`.
- Code diff details:
  - `vllm/models/deepseek_v41/compressor.py` modified +1/-1 (2 lines); hunks: -57,7 +57,7 @@ class CompressorMetadata:; symbols: CompressorMetadata, _ring_slot_mapping_kernel
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/compressor.py
@@ -57,7 +57,7 @@ class CompressorMetadata:
-@triton.jit
+@triton.jit(do_not_specialize=["block_table_stride", "num_actual_tokens", "num_tokens"])
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/compressor.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/compressor.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #58539 - [ROCm][DSv4.1][Perf] Use the shared prefill chunk plan in the ROCm sparse prefill

- Link: https://github.com/vllm-project/vllm/pull/58539
- Status/date: merged / 2026-09-30
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/amd/rocm.py`; associated commits `8ee40690331c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +11/-10, 58 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/rocm.py` modified +11/-10 (21 lines); hunks: -1379,7 +1379,6 @@ def _forward_prefill(; -1408,21 +1407,23 @@ def _forward_prefill(; symbols: _forward_prefill, touching `_forward_prefill`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/rocm.py` modified +11/-10 (21 lines); hunks: -1379,7 +1379,6 @@ def _forward_prefill(; -1408,21 +1407,23 @@ def _forward_prefill(; symbols: _forward_prefill
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/rocm.py
@@ -1379,7 +1379,6 @@ def _forward_prefill(
-        num_prefills = swa_metadata.num_prefills
@@ -1408,21 +1407,23 @@ def _forward_prefill(
-        num_chunks = (num_prefills + self.PREFILL_CHUNK_SIZE - 1) // (
-            self.PREFILL_CHUNK_SIZE
+        chunk_plan = swa_metadata.get_prefill_chunk_plan(
+            compress_ratio=self.compress_ratio,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/rocm.py` modified +11/-10
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/amd/rocm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #59327 - [Perf][DSv4.1] Faster Engram host lookups: sorted rows, inline big lookups

- Link: https://github.com/vllm-project/vllm/pull/59327
- Status/date: merged / 2026-10-01
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/amd/model.py`, `vllm/models/deepseek_v41/common/engram.py`, `vllm/models/deepseek_v41/nvidia/model.py`; associated commits `4c2d277643e2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +547/-556, 1396 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/common/engram.py` modified +490/-22 (512 lines); hunks: -34,30 +34,60; -583,12 +613,14 @@ def _engram_head_shard_weight_loader(; symbols: _engram_lookup_thresholds, _is_prime, _engram_head_shard_weight_loader, _engram_lookup_kernel, touching `_engram_lookup_thresholds, _is_prime, _engram_head_shard_weight_loader`; `vllm/models/deepseek_v41/nvidia/engram.py` removed +0/-497 (497 lines); hunks: -1,497 +0,0; symbols: _allocate_huge_page_storage, engram_head_shard_rank, engram_gathered_num_tokens, gather_engram_hashes, touching `_allocate_huge_page_storage, engram_head_shard_rank, engram_gathered_num_tokens`; `vllm/models/deepseek_v41/nvidia/model.py` modified +7/-2 (9 lines); hunks: -98,9 +98,14; `vllm/models/deepseek_v41/amd/model.py` modified +1/-5 (6 lines); hunks: -65,13 +65,9.
- Code diff details:
  - `vllm/models/deepseek_v41/common/engram.py` modified +490/-22 (512 lines); hunks: -34,30 +34,60; -583,12 +613,14 @@ def _engram_head_shard_weight_loader(; symbols: _engram_lookup_thresholds, _is_prime, _engram_head_shard_weight_loader, _engram_lookup_kernel
  - `vllm/models/deepseek_v41/nvidia/engram.py` removed +0/-497 (497 lines); hunks: -1,497 +0,0; symbols: _allocate_huge_page_storage, engram_head_shard_rank, engram_gathered_num_tokens, gather_engram_hashes
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +7/-2 (9 lines); hunks: -98,9 +98,14
  - `vllm/models/deepseek_v41/amd/model.py` modified +1/-5 (6 lines); hunks: -65,13 +65,9
  - `tests/kernels/test_engram.py` modified +25/-25 (50 lines); hunks: -9,13 +9,10; -111,7 +108,7 @@ def test_fused_engram_post_wkv_matches_reference(; symbols: test_fused_engram_post_wkv_matches_reference, test_engram_rejects_empty_head_shards, test_engram_head_shards_reconstruct_checkpoint
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/common/engram.py
@@ -34,30 +34,60 @@
+import ctypes
+import mmap
+import os
+import tempfile
+from contextlib import ExitStack
+from vllm.compilation.breakable_cudagraph import eager_break_during_capture
diff -- vllm/models/deepseek_v41/nvidia/engram.py
@@ -1,497 +0,0 @@
-# SPDX-License-Identifier: Apache-2.0
-# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
-"""NVIDIA Engram DP sharding, shared host storage, and asynchronous prefetch."""
-import ctypes
-import mmap
-import os
diff -- vllm/models/deepseek_v41/nvidia/model.py
@@ -98,9 +98,14 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/common/engram.py` modified +490/-22; `vllm/models/deepseek_v41/nvidia/engram.py` removed +0/-497; `vllm/models/deepseek_v41/nvidia/model.py` modified +7/-2; `vllm/models/deepseek_v41/amd/model.py` modified +1/-5
  - tests: `tests/kernels/test_engram.py` modified +25/-25
- Risk and verification: The diff ships test coverage in `tests/distributed/test_engram_dp_shard.py`, `tests/kernels/test_engram.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #58560 - [Bugfix][DSv4.1] Keep the compressor ring out of the null block

- Link: https://github.com/vllm-project/vllm/pull/58560
- Status/date: merged / 2026-10-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/compressor.py`; associated commits `49e0f4797853`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +20/-14, 67 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/compressor.py` modified +5/-1 (6 lines); hunks: -75,8 +75,12 @@ def _ring_slot_mapping_kernel(; symbols: _ring_slot_mapping_kernel, touching `_ring_slot_mapping_kernel`.
- Code diff details:
  - `vllm/models/deepseek_v41/compressor.py` modified +5/-1 (6 lines); hunks: -75,8 +75,12 @@ def _ring_slot_mapping_kernel(; symbols: _ring_slot_mapping_kernel
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/compressor.py
@@ -75,8 +75,12 @@ def _ring_slot_mapping_kernel(
+    # Block 0 is the null block. A request without a ring block (dummy or padding
+    # rows, which the runners fill with the null block) must not write.
-        slot_mapping_ptr + offsets, tl.where(valid, slot, -1), mask=offsets < num_tokens
+        slot_mapping_ptr + offsets,
+        tl.where(valid & (block != 0), slot, -1),
+        mask=offsets < num_tokens,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/compressor.py` modified +5/-1
- Risk and verification: The diff ships test coverage in `tests/kernels/test_compressor_kv_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #56720 - [ROCm][DSv4.1][Perf] One-pass dequantize and a gather-sized grid for the compressed K cache

- Link: https://github.com/vllm-project/vllm/pull/56720
- Status/date: merged / 2026-10-06
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/amd/rocm.py`, `vllm/models/deepseek_v41/common/ops/cache_utils.py`; associated commits `97bd8c74ebf1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +195/-2, 267 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +116/-2 (118 lines); hunks: -33,7 +33,7; -436,6 +436,95 @@ def _dequantize_and_gather_k_kernel(; symbols: _dequantize_and_gather_k_kernel, _dequantize_and_gather_k_one_pass_kernel, _dequantize_and_gather_k_mxfp8_kernel, _dequantize_and_gather_k_nvfp4_kernel, touching `_dequantize_and_gather_k_kernel, _dequantize_and_gather_k_one_pass_kernel, _dequantize_and_gather_k_mxfp8_kernel`; `vllm/models/deepseek_v41/amd/rocm.py` modified +5/-0 (5 lines); hunks: -1387,6 +1387,9 @@ def _forward_prefill(; -1438,6 +1441,8 @@ def _forward_prefill(; symbols: _forward_prefill, touching `_forward_prefill`.
- Code diff details:
  - `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +116/-2 (118 lines); hunks: -33,7 +33,7; -436,6 +436,95 @@ def _dequantize_and_gather_k_kernel(; symbols: _dequantize_and_gather_k_kernel, _dequantize_and_gather_k_one_pass_kernel, _dequantize_and_gather_k_mxfp8_kernel, _dequantize_and_gather_k_nvfp4_kernel
  - `vllm/models/deepseek_v41/amd/rocm.py` modified +5/-0 (5 lines); hunks: -1387,6 +1387,9 @@ def _forward_prefill(; -1438,6 +1441,8 @@ def _forward_prefill(; symbols: _forward_prefill
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/common/ops/cache_utils.py
@@ -33,7 +33,7 @@
-from vllm.utils.math_utils import next_power_of_2
+from vllm.utils.math_utils import cdiv, next_power_of_2
@@ -436,6 +436,95 @@ def _dequantize_and_gather_k_kernel(
+@triton.jit
+def _dequantize_and_gather_k_one_pass_kernel(
+    out_ptr,
diff -- vllm/models/deepseek_v41/amd/rocm.py
@@ -1387,6 +1387,9 @@ def _forward_prefill(
+        # CPU copy, so sizing the gather grid from it does not sync.
+        seq_lens_cpu = swa_metadata.prefill_seq_lens_cpu
+        assert seq_lens_cpu is not None
@@ -1438,6 +1441,8 @@ def _forward_prefill(
+                    max_gather_len=int(seq_lens_cpu[chunk_start:chunk_end].max())
+                    // self.compress_ratio,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +116/-2; `vllm/models/deepseek_v41/amd/rocm.py` modified +5/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/common/ops/cache_utils.py`, `vllm/models/deepseek_v41/amd/rocm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #59532 - [Perf][DSv4.1] Run decoder replay layers in CUDA graphs and trim in PIECEWISE graphs

- Link: https://github.com/vllm-project/vllm/pull/59532
- Status/date: merged / 2026-10-06
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v41_decoder_replay_layers.py`, `tests/models/test_deepseek_v41_replay_batch.py`, `vllm/models/deepseek_v41/decoder_replay_layers.py`, `vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py`, `vllm/models/deepseek_v41/nvidia/model.py` and 6 files; associated commits `eb2901b7356d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +445/-71, 801 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/model_state.py` modified +136/-32 (168 lines); hunks: -8,19 +8,28; -230,6 +239,31 @@ def __init__(; symbols: __init__, add_request, _prepare_replay_batch, touching `__init__, add_request, _prepare_replay_batch`; `vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py` added +102/-0 (102 lines); hunks: -0,0 +1,102; symbols: DecoderReplayCudaGraphManager, __init__, capture_replay_graphs, create_forward_fn, touching `DecoderReplayCudaGraphManager, __init__, capture_replay_graphs`; `vllm/models/deepseek_v41/decoder_replay_layers.py` modified +60/-17 (77 lines); hunks: -7,58 +7,101; symbols: ReplayBatch, DecoderReplayLayers, __init__, __call__, touching `ReplayBatch, DecoderReplayLayers, __init__`; `tests/models/test_deepseek_v41_decoder_replay_layers.py` modified +62/-6 (68 lines); hunks: -2,15 +2,26; -32,9 +43,9 @@ def _context(metadata):; symbols: _context, _set_replay_batch, run_layers, _graph_context, touching `_context, _set_replay_batch, run_layers`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/model_state.py` modified +136/-32 (168 lines); hunks: -8,19 +8,28; -230,6 +239,31 @@ def __init__(; symbols: __init__, add_request, _prepare_replay_batch
  - `vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py` added +102/-0 (102 lines); hunks: -0,0 +1,102; symbols: DecoderReplayCudaGraphManager, __init__, capture_replay_graphs, create_forward_fn
  - `vllm/models/deepseek_v41/decoder_replay_layers.py` modified +60/-17 (77 lines); hunks: -7,58 +7,101; symbols: ReplayBatch, DecoderReplayLayers, __init__, __call__
  - `tests/models/test_deepseek_v41_decoder_replay_layers.py` modified +62/-6 (68 lines); hunks: -2,15 +2,26; -32,9 +43,9 @@ def _context(metadata):; symbols: _context, _set_replay_batch, run_layers, _graph_context
  - `tests/models/test_deepseek_v41_replay_batch.py` modified +31/-14 (45 lines); hunks: -12,6 +12,7; -57,7 +58,8 @@ def state(monkeypatch):; symbols: state, _prepare, test_replay_batch_keeps_each_request_window, test_replay_batch_keeps_adaptive_verification_query_bound
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/model_state.py
@@ -8,19 +8,28 @@
+from vllm.compilation.breakable_cudagraph import is_breakable_cudagraph_enabled
-from vllm.distributed.parallel_state import get_dp_group
-from vllm.forward_context import DPMetadata, create_forward_context
-from vllm.models.deepseek_v41.decoder_replay_layers import DecoderReplayLayers
+from vllm.distributed.parallel_state import get_dp_group, get_pp_group
+from vllm.forward_context import BatchDescriptor, DPMetadata, create_forward_context
diff -- vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py
@@ -0,0 +1,102 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""CUDA graphs of the decoder replay layers on a step's replay batch."""
+from collections.abc import Callable
+from copy import copy
+from dataclasses import replace
diff -- vllm/models/deepseek_v41/decoder_replay_layers.py
@@ -7,58 +7,101 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/model_state.py` modified +136/-32; `vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py` added +102/-0; `vllm/models/deepseek_v41/decoder_replay_layers.py` modified +60/-17; `vllm/models/deepseek_v41/nvidia/model.py` modified +10/-0
  - tests: `tests/models/test_deepseek_v41_decoder_replay_layers.py` modified +62/-6; `tests/models/test_deepseek_v41_replay_batch.py` modified +31/-14
- Risk and verification: The selected diff files include tests in `tests/models/test_deepseek_v41_decoder_replay_layers.py`, `tests/models/test_deepseek_v41_replay_batch.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #60064 - [Model][DeepSeek-V4.1] Permute mega-attention wq_b / wo_a while loading

- Link: https://github.com/vllm-project/vllm/pull/60064
- Status/date: merged / 2026-10-06
- Trace source: `git log --name-only -- <model-files>` found it through `tests/kernels/test_dsv41_mega_attn_layouts.py`, `vllm/models/deepseek_v41/common/ops/fused_layout.py`, `vllm/models/deepseek_v41/nvidia/dspark.py`, `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py`, `vllm/models/deepseek_v41/nvidia/model.py`; associated commits `9a1f6fd4cbe4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +48/-94, 251 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` modified +11/-27 (38 lines); hunks: -32,8 +32,10; -182,7 +184,13 @@ def __init__(self, vllm_config: VllmConfig, *args, **kwargs...; symbols: __init__, _o_proj, finalize_loaded_weights, forward_mqa, touching `__init__, _o_proj, finalize_loaded_weights`; `vllm/models/deepseek_v41/common/ops/fused_layout.py` modified +12/-24 (36 lines); hunks: -12,6 +12,8; -60,27 +62,13 @@ def _bytes_view(t: torch.Tensor) -> torch.Tensor:; symbols: _bytes_view, permute_wq_b_, permute_wo_a_, permute_on_load, touching `_bytes_view, permute_wq_b_, permute_wo_a_`; `vllm/models/deepseek_v41/nvidia/dspark.py` modified +0/-14 (14 lines); hunks: -500,22 +500,8 @@ def _finalize_moe(self) -> None:; symbols: _finalize_moe, _finalize_attn, process_weights_after_loading, _remap_dspark_name, touching `_finalize_moe, _finalize_attn, process_weights_after_loading`; `vllm/models/deepseek_v41/nvidia/model.py` modified +0/-12 (12 lines); hunks: -1354,17 +1354,6 @@ def finalize_mega_moe_weights(self) -> None:; -1637,7 +1626,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; symbols: finalize_mega_moe_weights, finalize_mega_attn_weights, finalize_mhc_broadcast_weights, load_weights, touching `finalize_mega_moe_weights, finalize_mega_attn_weights, finalize_mhc_broadcast_weights`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` modified +11/-27 (38 lines); hunks: -32,8 +32,10; -182,7 +184,13 @@ def __init__(self, vllm_config: VllmConfig, *args, **kwargs...; symbols: __init__, _o_proj, finalize_loaded_weights, forward_mqa
  - `vllm/models/deepseek_v41/common/ops/fused_layout.py` modified +12/-24 (36 lines); hunks: -12,6 +12,8; -60,27 +62,13 @@ def _bytes_view(t: torch.Tensor) -> torch.Tensor:; symbols: _bytes_view, permute_wq_b_, permute_wo_a_, permute_on_load
  - `vllm/models/deepseek_v41/nvidia/dspark.py` modified +0/-14 (14 lines); hunks: -500,22 +500,8 @@ def _finalize_moe(self) -> None:; symbols: _finalize_moe, _finalize_attn, process_weights_after_loading, _remap_dspark_name
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +0/-12 (12 lines); hunks: -1354,17 +1354,6 @@ def finalize_mega_moe_weights(self) -> None:; -1637,7 +1626,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; symbols: finalize_mega_moe_weights, finalize_mega_attn_weights, finalize_mhc_broadcast_weights, load_weights
  - `tests/kernels/test_dsv41_mega_attn_layouts.py` modified +25/-17 (42 lines); hunks: -3,25 +3,34; -32,18 +41,17 @@ def test_permuted_wq_b_gemm_matches_permuted_activation():; symbols: _load, test_permuted_wq_b_gemm_matches_permuted_activation, test_permuted_wo_a_consumes_fused_output
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py
@@ -32,8 +32,10 @@
-    permute_wo_a_,
-    permute_wq_b_,
+    o_fused_chunk_permutation,
+    o_fused_permutation,
+    permute_on_load,
+    q_fused_permutation,
diff -- vllm/models/deepseek_v41/common/ops/fused_layout.py
@@ -12,6 +12,8 @@
+from vllm.model_executor.model_loader.weight_utils import composed_weight_loader
@@ -60,27 +62,13 @@ def _bytes_view(t: torch.Tensor) -> torch.Tensor:
-def permute_wq_b_(
-    weight: torch.Tensor, weight_scale: torch.Tensor, num_local_heads: int
-) -> None:
-    """Permute an MXFP8 ``wq_b`` shard's rows and per-row scales, in place."""
diff -- vllm/models/deepseek_v41/nvidia/dspark.py
@@ -500,22 +500,8 @@ def _finalize_moe(self) -> None:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` modified +11/-27; `vllm/models/deepseek_v41/common/ops/fused_layout.py` modified +12/-24; `vllm/models/deepseek_v41/nvidia/dspark.py` modified +0/-14; `vllm/models/deepseek_v41/nvidia/model.py` modified +0/-12
  - tests: `tests/kernels/test_dsv41_mega_attn_layouts.py` modified +25/-17
- Risk and verification: The selected diff files include tests in `tests/kernels/test_dsv41_mega_attn_layouts.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #60378 - [CI][ROCm] Skip DSv4.1 decoder replay graph test on ROCm

- Link: https://github.com/vllm-project/vllm/pull/60378
- Status/date: merged / 2026-10-07
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v41_decoder_replay_layers.py`; associated commits `02d8a94e610f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +4/-0, 18 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_deepseek_v41_decoder_replay_layers.py` modified +4/-0 (4 lines); hunks: -21,6 +21,7; -125,6 +126,9 @@ def _graph_context(num_tokens):; symbols: _graph_context, test_replay_graph_matches_eager, touching `_graph_context, test_replay_graph_matches_eager`.
- Code diff details:
  - `tests/models/test_deepseek_v41_decoder_replay_layers.py` modified +4/-0 (4 lines); hunks: -21,6 +21,7; -125,6 +126,9 @@ def _graph_context(num_tokens):; symbols: _graph_context, test_replay_graph_matches_eager
- Key code excerpts:

```diff
diff -- tests/models/test_deepseek_v41_decoder_replay_layers.py
@@ -21,6 +21,7 @@
+from vllm.platforms import current_platform
@@ -125,6 +126,9 @@ def _graph_context(num_tokens):
+@pytest.mark.skipif(
+    current_platform.is_rocm(), reason="decoder replay CUDA graphs are NVIDIA-only"
+)
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_deepseek_v41_decoder_replay_layers.py` modified +4/-0
- Risk and verification: The selected diff files include tests in `tests/models/test_deepseek_v41_decoder_replay_layers.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #60392 - [CI][ROCm] Re-enable the DSv4.1 decoder replay graph test on ROCm

- Link: https://github.com/vllm-project/vllm/pull/60392
- Status/date: merged / 2026-10-07
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v41_decoder_replay_layers.py`; associated commits `71f9a749203c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +2/-4, 27 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_deepseek_v41_decoder_replay_layers.py` modified +2/-4 (6 lines); hunks: -21,7 +21,6; -126,16 +125,15 @@ def _graph_context(num_tokens):; symbols: _graph_context, test_replay_graph_matches_eager, touching `_graph_context, test_replay_graph_matches_eager`.
- Code diff details:
  - `tests/models/test_deepseek_v41_decoder_replay_layers.py` modified +2/-4 (6 lines); hunks: -21,7 +21,6; -126,16 +125,15 @@ def _graph_context(num_tokens):; symbols: _graph_context, test_replay_graph_matches_eager
- Key code excerpts:

```diff
diff -- tests/models/test_deepseek_v41_decoder_replay_layers.py
@@ -21,7 +21,6 @@
-from vllm.platforms import current_platform
@@ -126,16 +125,15 @@ def _graph_context(num_tokens):
-@pytest.mark.skipif(
-    current_platform.is_rocm(), reason="decoder replay CUDA graphs are NVIDIA-only"
-)
+    # Mocking it true would capture into the cuMem pool, which breaks on ROCm.
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_deepseek_v41_decoder_replay_layers.py` modified +2/-4
- Risk and verification: The selected diff files include tests in `tests/models/test_deepseek_v41_decoder_replay_layers.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #59655 - [Bugfix] [Spec Decode] DeepSeek V4/V4.1 NVFP4: keep ignored MTP/DSpark experts on MXFP4

- Link: https://github.com/vllm-project/vllm/pull/59655
- Status/date: merged / 2026-10-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/evals/gsm8k/configs/DeepSeek-V4.1-Flash-NVFP4-DSpark-TP4.yaml`, `vllm/models/deepseek_v41/quant_config.py`; associated commits `8faac3dd2af3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +125/-2, 206 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/quant_config.py` modified +30/-2 (32 lines); hunks: -4,8 +4,11; -23,6 +26,7; symbols: __init__, moe_quant_algo, _is_nvfp4_expert_layer, _get_nvfp4_config, touching `__init__, moe_quant_algo, _is_nvfp4_expert_layer`; `tests/evals/gsm8k/configs/DeepSeek-V4.1-Flash-NVFP4-DSpark-TP4.yaml` added +15/-0 (15 lines); hunks: -0,0 +1,15.
- Code diff details:
  - `vllm/models/deepseek_v41/quant_config.py` modified +30/-2 (32 lines); hunks: -4,8 +4,11; -23,6 +26,7; symbols: __init__, moe_quant_algo, _is_nvfp4_expert_layer, _get_nvfp4_config
  - `tests/evals/gsm8k/configs/DeepSeek-V4.1-Flash-NVFP4-DSpark-TP4.yaml` added +15/-0 (15 lines); hunks: -0,0 +1,15
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/quant_config.py
@@ -4,8 +4,11 @@
+import fnmatch
+import regex as re
@@ -23,6 +26,7 @@
+_EXPERTS_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.ffn\.experts$")
@@ -54,6 +58,7 @@ def __init__(self, *args, **kwargs):
+        self._modelopt_ignore: tuple[str, ...] = ()
diff -- tests/evals/gsm8k/configs/DeepSeek-V4.1-Flash-NVFP4-DSpark-TP4.yaml
@@ -0,0 +1,15 @@
+model_name: "nvidia/DeepSeek-V4.1-Flash-NVFP4"
+accuracy_threshold: 0.88
+tolerance: 0.03
+# The bundled DSpark draft (mtp.*) stays MXFP4 in this checkpoint. Loading it
+# as NVFP4 keeps accuracy but drops acceptance length to 1.0 (3.57 when correct).
+min_acceptance_length: 2.5
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/quant_config.py` modified +30/-2
  - tests: `tests/evals/gsm8k/configs/DeepSeek-V4.1-Flash-NVFP4-DSpark-TP4.yaml` added +15/-0
- Risk and verification: The selected diff files include tests in `tests/evals/gsm8k/configs/DeepSeek-V4.1-Flash-NVFP4-DSpark-TP4.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #56638 - [ROCm][DSv4.1][Perf] Replace the Torch prefill combine with the shared combine_topk_swa_indices kernel

- Link: https://github.com/vllm-project/vllm/pull/56638
- Status/date: merged / 2026-10-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/v1/attention/test_deepseek_v4_swa_visible.py`, `vllm/models/deepseek_v41/amd/rocm.py`, `vllm/models/deepseek_v41/common/ops/cache_utils.py`; associated commits `fb2ac82458cf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +185/-170, 439 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/rocm.py` modified +4/-160 (164 lines); hunks: -26,7 +26,10; -129,165 +132,6 @@ def apply_pre_quantized_block_scaled_mm(; symbols: apply_pre_quantized_block_scaled_mm, _combine_topk_swa_indices_kernel, combine_topk_swa_indices, _compute_topk_lens_kernel, touching `apply_pre_quantized_block_scaled_mm, _combine_topk_swa_indices_kernel, combine_topk_swa_indices`; `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +7/-3 (10 lines); hunks: -1089,7 +1089,8 @@ def kernel(; -1100,17 +1101,20 @@ def kernel(; symbols: kernel, touching `kernel`; `tests/v1/attention/test_deepseek_v4_swa_visible.py` modified +17/-6 (23 lines); hunks: -302,8 +302,13 @@ def combine_case(; -326,7 +331,11 @@ def combine_case(; symbols: combine_case, test_combine_topk_swa_with_image_spans, test_v41_combine_topk_swa_stops_at_replay_start, touching `combine_case, test_combine_topk_swa_with_image_spans, test_v41_combine_topk_swa_stops_at_replay_start`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/rocm.py` modified +4/-160 (164 lines); hunks: -26,7 +26,10; -129,165 +132,6 @@ def apply_pre_quantized_block_scaled_mm(; symbols: apply_pre_quantized_block_scaled_mm, _combine_topk_swa_indices_kernel, combine_topk_swa_indices, _compute_topk_lens_kernel
  - `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +7/-3 (10 lines); hunks: -1089,7 +1089,8 @@ def kernel(; -1100,17 +1101,20 @@ def kernel(; symbols: kernel
  - `tests/v1/attention/test_deepseek_v4_swa_visible.py` modified +17/-6 (23 lines); hunks: -302,8 +302,13 @@ def combine_case(; -326,7 +331,11 @@ def combine_case(; symbols: combine_case, test_combine_topk_swa_with_image_spans, test_v41_combine_topk_swa_stops_at_replay_start
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/rocm.py
@@ -26,7 +26,10 @@
-from vllm.models.deepseek_v41.common.ops import dequantize_and_gather_k_cache
+from vllm.models.deepseek_v41.common.ops import (
+    combine_topk_swa_indices,
+    dequantize_and_gather_k_cache,
+)
@@ -129,165 +132,6 @@ def apply_pre_quantized_block_scaled_mm(
diff -- vllm/models/deepseek_v41/common/ops/cache_utils.py
@@ -1089,7 +1089,8 @@ def kernel(
-                topk_len = tl.minimum((pos + 1) // COMPRESS_RATIO, TOP_K)
+                # Warmup batches can put pos below zero; keep the length >= 0.
+                topk_len = tl.maximum(tl.minimum((pos + 1) // COMPRESS_RATIO, TOP_K), 0)
@@ -1100,17 +1101,20 @@ def kernel(
-            swa_len = pos - swa_start + 1
+            swa_len = tl.maximum(pos - swa_start + 1, 0)
diff -- tests/v1/attention/test_deepseek_v4_swa_visible.py
@@ -302,8 +302,13 @@ def combine_case(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/rocm.py` modified +4/-160; `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +7/-3
  - tests: `tests/v1/attention/test_deepseek_v4_swa_visible.py` modified +17/-6
- Risk and verification: The selected diff files include tests in `tests/v1/attention/test_deepseek_v4_swa_visible.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #59894 - [Perf][DSv4.1] Trim the last KV-source layer in decoder replay

- Link: https://github.com/vllm-project/vllm/pull/59894
- Status/date: merged / 2026-10-09
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v41_decoder_replay_layers.py`, `tests/models/test_deepseek_v41_replay_batch.py`, `vllm/models/deepseek_v41/attention.py`, `vllm/models/deepseek_v41/decoder_replay_layers.py`, `vllm/models/deepseek_v41/nvidia/model.py` and 6 files; associated commits `ad73a4740dd7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +219/-75, 550 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/model_state.py` modified +44/-30 (74 lines); hunks: -238,12 +238,13 @@ def __init__(; -263,7 +264,7 @@ def __init__(; symbols: __init__, add_request, _prepare_replay_batch, touching `__init__, add_request, _prepare_replay_batch`; `vllm/models/deepseek_v41/nvidia/model.py` modified +48/-14 (62 lines); hunks: -623,6 +623,40 @@ def forward(; -765,10 +799,12 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: forward, write_kv, DeepseekV4Model, __init__, touching `forward, write_kv, DeepseekV4Model`; `vllm/models/deepseek_v41/decoder_replay_layers.py` modified +34/-14 (48 lines); hunks: -2,8 +2,8; -21,6 +21,7; symbols: ReplayBatch, DecoderReplayLayers, __init__, __call__, touching `ReplayBatch, DecoderReplayLayers, __init__`; `tests/models/test_deepseek_v41_replay_batch.py` modified +37/-8 (45 lines); hunks: -11,6 +11,12; -59,7 +65,7 @@ def state(monkeypatch):; symbols: state, prepare_attn, _slot_mappings, _prepare, touching `state, prepare_attn, _slot_mappings`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/model_state.py` modified +44/-30 (74 lines); hunks: -238,12 +238,13 @@ def __init__(; -263,7 +264,7 @@ def __init__(; symbols: __init__, add_request, _prepare_replay_batch
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +48/-14 (62 lines); hunks: -623,6 +623,40 @@ def forward(; -765,10 +799,12 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: forward, write_kv, DeepseekV4Model, __init__
  - `vllm/models/deepseek_v41/decoder_replay_layers.py` modified +34/-14 (48 lines); hunks: -2,8 +2,8; -21,6 +21,7; symbols: ReplayBatch, DecoderReplayLayers, __init__, __call__
  - `tests/models/test_deepseek_v41_replay_batch.py` modified +37/-8 (45 lines); hunks: -11,6 +11,12; -59,7 +65,7 @@ def state(monkeypatch):; symbols: state, prepare_attn, _slot_mappings, _prepare
  - `tests/models/test_deepseek_v41_decoder_replay_layers.py` modified +28/-9 (37 lines); hunks: -67,10 +67,8 @@ def _states(num_tokens: int):; -80,7 +78,8 @@ def run_layers(hidden_states, positions, input_ids, pre_mix, p...; symbols: _states, test_run_gathers_states_and_realigns_shared_indexer_buffers, test_run_gathers_states, run_layers
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/model_state.py
@@ -238,12 +238,13 @@ def __init__(
-            self._replay_attn_groups: list[list[AttentionGroup]] | None = None
+            # The replay layers' and the first one's SWA attention groups.
+            self._replay_attn_groups: (
+                tuple[list[list[AttentionGroup]], list[list[AttentionGroup]]] | None
+            ) = None
-        # PIECEWISE graphs of this many tokens or more break out to the replay batch.
diff -- vllm/models/deepseek_v41/nvidia/model.py
@@ -623,6 +623,40 @@ def forward(
+    def write_kv(
+        self,
+        x: torch.Tensor | MoEOutput,
+        positions: torch.Tensor,
+        input_ids: torch.Tensor | None,
+        pre_mix: torch.Tensor,
diff -- vllm/models/deepseek_v41/decoder_replay_layers.py
@@ -2,8 +2,8 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/model_state.py` modified +44/-30; `vllm/models/deepseek_v41/nvidia/model.py` modified +48/-14; `vllm/models/deepseek_v41/decoder_replay_layers.py` modified +34/-14; `vllm/models/deepseek_v41/attention.py` modified +28/-0
  - tests: `tests/models/test_deepseek_v41_replay_batch.py` modified +37/-8; `tests/models/test_deepseek_v41_decoder_replay_layers.py` modified +28/-9
- Risk and verification: The selected diff files include tests in `tests/models/test_deepseek_v41_replay_batch.py`, `tests/models/test_deepseek_v41_decoder_replay_layers.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #59923 - [Perf][DSv4.1] Exchange packed FP8 Engram rows across DP and feed wkv MXFP8

- Link: https://github.com/vllm-project/vllm/pull/59923
- Status/date: merged / 2026-10-09
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/common/engram.py`, `vllm/models/deepseek_v41/common/ops/query_quant.py`, `vllm/models/deepseek_v41/nvidia/model.py`, `vllm/models/deepseek_v41/nvidia/ops/engram_peer.py`; associated commits `efaca9547dbd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +505/-31, 698 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/common/engram.py` modified +213/-10 (223 lines); hunks: -62,16 +62,27; -644,8 +655,10 @@ def _engram_lookup_kernel(; symbols: _engram_lookup_kernel, engram_head_shard_rank, _storage, lookup, touching `_engram_lookup_kernel, engram_head_shard_rank, _storage`; `vllm/models/deepseek_v41/nvidia/ops/engram_peer.py` added +173/-0 (173 lines); hunks: -0,0 +1,173; symbols: _peer_lookup_kernel, EngramPeerExchange, __init__, create, touching `_peer_lookup_kernel, EngramPeerExchange, __init__`; `vllm/models/deepseek_v41/nvidia/model.py` modified +21/-9 (30 lines); hunks: -100,6 +100,7; -743,6 +744,14 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, forward, touching `__init__, forward`; `vllm/models/deepseek_v41/common/ops/query_quant.py` modified +14/-10 (24 lines); hunks: -21,6 +21,18 @@ def _norm_row(x, weight, row, stride, eps, SIZE: tl.constexpr...; -68,14 +80,7 @@ def _q_kv_norm_quant_kernel(; symbols: _norm_row, mxfp8_scale_offset, mxfp8_scale_bytes, _q_kv_norm_quant_kernel, touching `_norm_row, mxfp8_scale_offset, mxfp8_scale_bytes`.
- Code diff details:
  - `vllm/models/deepseek_v41/common/engram.py` modified +213/-10 (223 lines); hunks: -62,16 +62,27; -644,8 +655,10 @@ def _engram_lookup_kernel(; symbols: _engram_lookup_kernel, engram_head_shard_rank, _storage, lookup
  - `vllm/models/deepseek_v41/nvidia/ops/engram_peer.py` added +173/-0 (173 lines); hunks: -0,0 +1,173; symbols: _peer_lookup_kernel, EngramPeerExchange, __init__, create
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +21/-9 (30 lines); hunks: -100,6 +100,7; -743,6 +744,14 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, forward
  - `vllm/models/deepseek_v41/common/ops/query_quant.py` modified +14/-10 (24 lines); hunks: -21,6 +21,18 @@ def _norm_row(x, weight, row, stride, eps, SIZE: tl.constexpr...; -68,14 +80,7 @@ def _q_kv_norm_quant_kernel(; symbols: _norm_row, mxfp8_scale_offset, mxfp8_scale_bytes, _q_kv_norm_quant_kernel
  - `tests/kernels/test_engram.py` modified +11/-2 (13 lines); hunks: -7,6 +7,9; -714,8 +717,9 @@ def test_engram_lookup_reuses_jit_across_token_shapes():; symbols: test_engram_lookup_reuses_jit_across_token_shapes, test_engram_lookup_matches_torch
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/common/engram.py
@@ -62,16 +62,27 @@
+from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
+from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
+from vllm.models.deepseek_v41.common.ops.query_quant import (
+    can_fuse_query_quant,
+    mxfp8_scale_bytes,
+    mxfp8_scale_offset,
diff -- vllm/models/deepseek_v41/nvidia/ops/engram_peer.py
@@ -0,0 +1,173 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Symmetric-memory Engram exchange for slots below ENGRAM_A2A_MIN_SLOT."""
+from typing import TYPE_CHECKING
+import torch
+import torch.distributed as dist
diff -- vllm/models/deepseek_v41/nvidia/model.py
@@ -100,6 +100,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/common/engram.py` modified +213/-10; `vllm/models/deepseek_v41/nvidia/ops/engram_peer.py` added +173/-0; `vllm/models/deepseek_v41/nvidia/model.py` modified +21/-9; `vllm/models/deepseek_v41/common/ops/query_quant.py` modified +14/-10
  - tests: `tests/kernels/test_engram.py` modified +11/-2
- Risk and verification: The selected diff files include tests in `tests/kernels/test_engram.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #60397 - [ROCm][Perf][DSv4.1] Mono decode layer for DeepSeek-V4.1-Flash on MI355X

- Link: https://github.com/vllm-project/vllm/pull/60397
- Status/date: merged / 2026-10-10
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_dsv41_mono_decode.py`, `tests/models/test_dsv41_mono_layers.py`, `tests/models/test_dsv41_mono_numerics.py`, `vllm/models/deepseek_v41/amd/model.py`, `vllm/models/deepseek_v41/amd/mono/README.md` and 31 files; associated commits `193922d6ff5f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 33 files, +9119/-2, 9218 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/mono/stages/moe.py` added +1635/-0 (1635 lines); hunks: -0,0 +1,1635; symbols: scratch_layout, peer_bytes, ffn_offset, region_pair, touching `scratch_layout, peer_bytes, ffn_offset`; `vllm/models/deepseek_v41/amd/mono/layer.py` added +940/-0 (940 lines); hunks: -0,0 +1,940; symbols: MonoBuild, _moe_key, _front_key, _back_key, touching `MonoBuild, _moe_key, _front_key`; `vllm/models/deepseek_v41/amd/mono/attention/back.py` added +884/-0 (884 lines); hunks: -0,0 +1,884; symbols: BackBuild, plus, head_groups, chunk_keys, touching `BackBuild, plus, head_groups`; `vllm/models/deepseek_v41/amd/mono/attention/front.py` added +662/-0 (662 lines); hunks: -0,0 +1,662; symbols: FrontBuild, plus, publish, await_flags, touching `FrontBuild, plus, publish`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/mono/stages/moe.py` added +1635/-0 (1635 lines); hunks: -0,0 +1,1635; symbols: scratch_layout, peer_bytes, ffn_offset, region_pair
  - `vllm/models/deepseek_v41/amd/mono/layer.py` added +940/-0 (940 lines); hunks: -0,0 +1,940; symbols: MonoBuild, _moe_key, _front_key, _back_key
  - `vllm/models/deepseek_v41/amd/mono/attention/back.py` added +884/-0 (884 lines); hunks: -0,0 +1,884; symbols: BackBuild, plus, head_groups, chunk_keys
  - `vllm/models/deepseek_v41/amd/mono/attention/front.py` added +662/-0 (662 lines); hunks: -0,0 +1,662; symbols: FrontBuild, plus, publish, await_flags
  - `tests/models/test_dsv41_mono_numerics.py` added +529/-0 (529 lines); hunks: -0,0 +1,529; symbols: _on_cdna4, _cos, _rel, _paged_cache
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/mono/stages/moe.py
@@ -0,0 +1,1635 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6, MIT License,
+# Copyright (C) 2026, Advanced Micro Devices, Inc.:
+# atom/models/deepseek_v41/mono/kernels/moe.py
+"""The mono layer's MoE stages: one V4.1 layer's FFN, from the FFN seam's normed
diff -- vllm/models/deepseek_v41/amd/mono/layer.py
@@ -0,0 +1,940 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""The mono decode layer's two launches (README): K1 = the attention seam
+(``stages.seam``: slice, gate, the norm into vLLM's MXFP8) + the attention front
+(``attention.front``); K2 = the attention back (``attention.back``, wo_b pushed
+to every rank) + the FFN seam (the TP sum folded in) + the MoE (``stages.moe``,
diff -- vllm/models/deepseek_v41/amd/mono/attention/back.py
@@ -0,0 +1,884 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/mono/stages/moe.py` added +1635/-0; `vllm/models/deepseek_v41/amd/mono/layer.py` added +940/-0; `vllm/models/deepseek_v41/amd/mono/attention/back.py` added +884/-0; `vllm/models/deepseek_v41/amd/mono/attention/front.py` added +662/-0; `vllm/models/deepseek_v41/amd/mono/attention/device.py` added +504/-0; `vllm/models/deepseek_v41/amd/mono/runner.py` added +437/-0
  - tests: `tests/models/test_dsv41_mono_numerics.py` added +529/-0
- Risk and verification: The selected diff files include tests in `tests/models/test_dsv41_mono_numerics.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #61041 - [Bugfix][DSv4.1] Match decoder-replay input_ids dtype for FlashInfer MegaMoE

- Link: https://github.com/vllm-project/vllm/pull/61041
- Status/date: merged / 2026-10-12
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v41_decoder_replay_layers.py`, `vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py`; associated commits `ffec221276fa`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +19/-5, 66 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_deepseek_v41_decoder_replay_layers.py` modified +15/-2 (17 lines); hunks: -8,6 +8,7; -144,8 +145,18 @@ def test_piecewise_graphs_break_out_by_size():; symbols: test_piecewise_graphs_break_out_by_size, test_replay_graph_matches_eager, run_layers, touching `test_piecewise_graphs_break_out_by_size, test_replay_graph_matches_eager, run_layers`; `vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py` modified +4/-3 (7 lines); hunks: -10,7 +10,7; -56,8 +56,9 @@ def __init__(self, vllm_config: VllmConfig, device, layers: De...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tests/models/test_deepseek_v41_decoder_replay_layers.py` modified +15/-2 (17 lines); hunks: -8,6 +8,7; -144,8 +145,18 @@ def test_piecewise_graphs_break_out_by_size():; symbols: test_piecewise_graphs_break_out_by_size, test_replay_graph_matches_eager, run_layers
  - `vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py` modified +4/-3 (7 lines); hunks: -10,7 +10,7; -56,8 +56,9 @@ def __init__(self, vllm_config: VllmConfig, device, layers: De...; symbols: __init__
- Key code excerpts:

```diff
diff -- tests/models/test_deepseek_v41_decoder_replay_layers.py
@@ -8,6 +8,7 @@
+from vllm.config.kernel import FLASHINFER_MOE_EP_BACKENDS, NATIVE_MEGA_MOE_BACKENDS
@@ -144,8 +145,18 @@ def test_piecewise_graphs_break_out_by_size():
-def test_replay_graph_matches_eager(monkeypatch):
-    """The replay graph of the next captured size pads and runs the rows."""
+@pytest.mark.parametrize(
+    ("moe_backend", "ids_dtype"),
diff -- vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py
@@ -10,7 +10,7 @@
-from vllm.config.kernel import MEGA_MOE_BACKENDS
+from vllm.config.kernel import NATIVE_MEGA_MOE_BACKENDS
@@ -56,8 +56,9 @@ def __init__(self, vllm_config: VllmConfig, device, layers: DecoderReplayLayers)
-        mega_moe = vllm_config.kernel_config.moe_backend in MEGA_MOE_BACKENDS
-        ids = torch.int64 if mega_moe else torch.int32
+        # DeepseekV4Model.forward casts input_ids to int64 for native MegaMoE only.
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_deepseek_v41_decoder_replay_layers.py` modified +15/-2
  - runtime: `vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py` modified +4/-3
- Risk and verification: The selected diff files include tests in `tests/models/test_deepseek_v41_decoder_replay_layers.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #61082 - [ROCm][Perf][DSv4.1] Mono decode on every backbone layer

- Link: https://github.com/vllm-project/vllm/pull/61082
- Status/date: merged / 2026-10-13
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_dsv41_mono_decode.py`, `tests/models/test_dsv41_mono_layers.py`, `vllm/models/deepseek_v41/amd/model.py`, `vllm/models/deepseek_v41/amd/mono/README.md`, `vllm/models/deepseek_v41/amd/mono/attention/back.py` and 10 files; associated commits `cc2a6eea1a9f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +379/-111, 1026 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/mono_decode.py` modified +87/-28 (115 lines); hunks: -1,15 +1,16; -20,7 +21,7; symbols: _mono_runner, _unsupported_moe, _select, MonoDecodeLayer, touching `_mono_runner, _unsupported_moe, _select`; `vllm/models/deepseek_v41/amd/mono/layer.py` modified +81/-3 (84 lines); hunks: -58,6 +58,12 @@ class MonoBuild:; -100,6 +106,7 @@ def place(regions):; symbols: MonoBuild, _moe_key, place, K1Lds, touching `MonoBuild, _moe_key, place`; `tests/models/test_dsv41_mono_decode.py` modified +69/-14 (83 lines); hunks: -27,21 +27,25 @@ def forward(self, *args, **kwargs):; -77,7 +81,12 @@ def run(monkeypatch):; symbols: forward, first_pre_mix, ffn, _layer, touching `forward, first_pre_mix, ffn`; `tests/models/test_dsv41_mono_layers.py` modified +30/-25 (55 lines); hunks: -1,7 +1,7; -10,12 +10,13; symbols: _decode, test_mono_decode_matches_the_model, touching `_decode, test_mono_decode_matches_the_model`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/mono_decode.py` modified +87/-28 (115 lines); hunks: -1,15 +1,16; -20,7 +21,7; symbols: _mono_runner, _unsupported_moe, _select, MonoDecodeLayer
  - `vllm/models/deepseek_v41/amd/mono/layer.py` modified +81/-3 (84 lines); hunks: -58,6 +58,12 @@ class MonoBuild:; -100,6 +106,7 @@ def place(regions):; symbols: MonoBuild, _moe_key, place, K1Lds
  - `tests/models/test_dsv41_mono_decode.py` modified +69/-14 (83 lines); hunks: -27,21 +27,25 @@ def forward(self, *args, **kwargs):; -77,7 +81,12 @@ def run(monkeypatch):; symbols: forward, first_pre_mix, ffn, _layer
  - `tests/models/test_dsv41_mono_layers.py` modified +30/-25 (55 lines); hunks: -1,7 +1,7; -10,12 +10,13; symbols: _decode, test_mono_decode_matches_the_model
  - `vllm/models/deepseek_v41/amd/mono/runner.py` modified +33/-6 (39 lines); hunks: -16,12 +16,13; -170,6 +171,12 @@ def __init__(self, tp: int, rank: int, group, device: torch...; symbols: __init__, scratch, first_pre_mix, supports
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/mono_decode.py
@@ -1,15 +1,16 @@
-"""DeepSeek-V4.1 mono decode layer on ROCm CDNA4 (``VLLM_ROCM_MONO_DECODE=1``).
+"""DeepSeek-V4.1 mono decode layer on ROCm CDNA4 (``--monokernel``).
-weights, the TP reductions inside the kernels. A layer runs whole when it has
-the standard seam and no compressor or indexer of its own (compress ratio 1 or
-2) over ``fp8_ds_mla`` records. Any other backbone layer (the first, the Engram
-layers, the compressor / indexer layers) keeps vLLM's attention seam and
diff -- vllm/models/deepseek_v41/amd/mono/layer.py
@@ -58,6 +58,12 @@ class MonoBuild:
+    # K1's seam folds the previous layer's output into the residual; off for a
+    # residual that arrives settled (the first layer, after an Engram)
+    fold: bool = True
+    # the layer selects its own top-k (an index source): K1 hands its normed
+    # input and qr out for vLLM's indexer, K2 builds the key table
+    index: bool = False
diff -- tests/models/test_dsv41_mono_decode.py
@@ -27,21 +27,25 @@ def forward(self, *args, **kwargs):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/mono_decode.py` modified +87/-28; `vllm/models/deepseek_v41/amd/mono/layer.py` modified +81/-3; `vllm/models/deepseek_v41/amd/mono/runner.py` modified +33/-6; `vllm/models/deepseek_v41/amd/mono/attention/front.py` modified +23/-5; `vllm/models/deepseek_v41/amd/mono/stages/seam.py` modified +15/-9; `vllm/models/deepseek_v41/amd/mono/README.md` modified +13/-10
  - tests: `tests/models/test_dsv41_mono_decode.py` modified +69/-14; `tests/models/test_dsv41_mono_layers.py` modified +30/-25
- Risk and verification: The selected diff files include tests in `tests/models/test_dsv41_mono_decode.py`, `tests/models/test_dsv41_mono_layers.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #59039 - [ROCm][Perf][DSv4.1] Enable decoder SWA bounded replay

- Link: https://github.com/vllm-project/vllm/pull/59039
- Status/date: merged / 2026-10-13
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v41_amd_replay_forward.py`, `tests/models/test_deepseek_v41_replay_batch.py`, `vllm/models/deepseek_v41/amd/model.py`, `vllm/models/deepseek_v41/amd/vl_model.py`, `vllm/models/deepseek_v41/attention.py` and 6 files; associated commits `c077dc663d92`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +705/-43, 866 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_deepseek_v41_amd_replay_forward.py` added +329/-0 (329 lines); hunks: -0,0 +1,329; symbols: _RocmKvInsert, __init__, write, assert_matches_forward, touching `_RocmKvInsert, __init__, write`; `vllm/models/deepseek_v41/amd/model.py` modified +271/-20 (291 lines); hunks: -62,6 +62,7; -411,6 +412,42 @@ def forward(; symbols: forward, write_kv, DeepseekV4Model, __init__, touching `forward, write_kv, DeepseekV4Model`; `tests/models/test_deepseek_v41_replay_batch.py` modified +75/-0 (75 lines); hunks: -290,6 +290,81 @@ def test_idle_dp_rank_dummy_trims_with_its_peers(dp_state):; symbols: test_idle_dp_rank_dummy_trims_with_its_peers, test_zero_prefix_window_warms_gather_and_skips_pad, pad_warmup, gather_warmup, touching `test_idle_dp_rank_dummy_trims_with_its_peers, test_zero_prefix_window_warms_gather_and_skips_pad, pad_warmup`; `vllm/models/deepseek_v41/nvidia/model_state.py` modified +17/-17 (34 lines); hunks: -337,7 +337,7 @@ def prepare_attn(; -349,7 +349,7 @@ def prepare_attn(; symbols: prepare_attn, _warm_up_replay_kernels, touching `prepare_attn, _warm_up_replay_kernels`.
- Code diff details:
  - `tests/models/test_deepseek_v41_amd_replay_forward.py` added +329/-0 (329 lines); hunks: -0,0 +1,329; symbols: _RocmKvInsert, __init__, write, assert_matches_forward
  - `vllm/models/deepseek_v41/amd/model.py` modified +271/-20 (291 lines); hunks: -62,6 +62,7; -411,6 +412,42 @@ def forward(; symbols: forward, write_kv, DeepseekV4Model, __init__
  - `tests/models/test_deepseek_v41_replay_batch.py` modified +75/-0 (75 lines); hunks: -290,6 +290,81 @@ def test_idle_dp_rank_dummy_trims_with_its_peers(dp_state):; symbols: test_idle_dp_rank_dummy_trims_with_its_peers, test_zero_prefix_window_warms_gather_and_skips_pad, pad_warmup, gather_warmup
  - `vllm/models/deepseek_v41/nvidia/model_state.py` modified +17/-17 (34 lines); hunks: -337,7 +337,7 @@ def prepare_attn(; -349,7 +349,7 @@ def prepare_attn(; symbols: prepare_attn, _warm_up_replay_kernels
  - `vllm/models/deepseek_v41/attention.py` modified +5/-5 (10 lines); hunks: -547,11 +547,11 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- tests/models/test_deepseek_v41_amd_replay_forward.py
@@ -0,0 +1,329 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""What the AMD replay forward does with a prefill longer than the window.
+The cut in this fixture is layer 1, so replay starts at layer 1. That is the
+same boundary as production layer 20, on a 4-layer stand-in. The final
+``mhc_post`` and the aux capture at that cut both run on the window rows.
diff -- vllm/models/deepseek_v41/amd/model.py
@@ -62,6 +62,7 @@
+from vllm.models.deepseek_v41.decoder_replay_layers import DecoderReplayLayers
@@ -411,6 +412,42 @@ def forward(
+    def write_kv(
+        self,
+        x: torch.Tensor,
+        positions: torch.Tensor,
diff -- tests/models/test_deepseek_v41_replay_batch.py
@@ -290,6 +290,81 @@ def test_idle_dp_rank_dummy_trims_with_its_peers(dp_state):
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_deepseek_v41_amd_replay_forward.py` added +329/-0; `tests/models/test_deepseek_v41_replay_batch.py` modified +75/-0
  - runtime: `vllm/models/deepseek_v41/amd/model.py` modified +271/-20; `vllm/models/deepseek_v41/nvidia/model_state.py` modified +17/-17; `vllm/models/deepseek_v41/attention.py` modified +5/-5; `vllm/models/deepseek_v41/amd/vl_model.py` modified +5/-0
- Risk and verification: The selected diff files include tests in `tests/models/test_deepseek_v41_amd_replay_forward.py`, `tests/models/test_deepseek_v41_replay_batch.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #61697 - [ROCm] Bump AITER to v0.1.25 and relax the DSv4.1 mono MoE tolerance

- Link: https://github.com/vllm-project/vllm/pull/61697
- Status/date: merged / 2026-10-14
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_dsv41_mono_numerics.py`; associated commits `273a04964ed9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +8/-4, 40 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_dsv41_mono_numerics.py` modified +6/-2 (8 lines); hunks: -468,7 +468,10 @@ def top6(x):; -479,7 +482,8 @@ def top6(x):; symbols: top6, touching `top6`.
- Code diff details:
  - `tests/models/test_dsv41_mono_numerics.py` modified +6/-2 (8 lines); hunks: -468,7 +468,10 @@ def top6(x):; -479,7 +482,8 @@ def top6(x):; symbols: top6
- Key code excerpts:

```diff
diff -- tests/models/test_dsv41_mono_numerics.py
@@ -468,7 +468,10 @@ def top6(x):
-        assert _cos(o[0], same_in) > 0.9999 and _rel(o[0], same_in) < 0.015, tag
+        # TODO: back to cos > 0.9999, rel < 0.015 once
+        # https://github.com/ROCm/aiter/issues/6548 is fixed: aiter's fused-FP8
+        # stage-1 MoE kernels use another MXFP8 scale rule (1.53% at TP4)
+        assert _cos(o[0], same_in) > 0.9998 and _rel(o[0], same_in) < 0.02, tag
@@ -479,7 +482,8 @@ def top6(x):
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_dsv41_mono_numerics.py` modified +6/-2
- Risk and verification: The selected diff files include tests in `tests/models/test_dsv41_mono_numerics.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #58151 - [ROCm][DSv4.1] Enable DSpark adaptive verification

- Link: https://github.com/vllm-project/vllm/pull/58151
- Status/date: merged / 2026-10-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/v1/attention/test_deepseek_v4_rocm_adaptive.py`, `vllm/models/deepseek_v41/amd/rocm.py`; associated commits `10d2c6083d3b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +360/-26, 510 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/rocm.py` modified +33/-2 (35 lines); hunks: -8,6 +8,7; -41,6 +42,7; symbols: DeepseekV4ROCMAiterSparseSWAMetadata, DeepseekV41ROCMAiterMLASparseMetadataBuilder, get_cudagraph_support, DeepseekV4ROCMAiterSparseSWAMetadataBuilder, touching `DeepseekV4ROCMAiterSparseSWAMetadata, DeepseekV41ROCMAiterMLASparseMetadataBuilder, get_cudagraph_support`; `tests/v1/attention/test_deepseek_v4_rocm_adaptive.py` modified +52/-17 (69 lines); hunks: -10,6 +10,10; -51,7 +55,7 @@ def _make_indexer_builder(*, adaptive: bool, capacity: int = 12):; symbols: _make_indexer_builder, test_deepseek_v4_rocm_adaptive_builders_support_varlen_full_graphs, test_deepseek_rocm_adaptive_builders_support_varlen_full_graphs, touching `_make_indexer_builder, test_deepseek_v4_rocm_adaptive_builders_support_varlen_full_graphs, test_deepseek_rocm_adaptive_builders_support_varlen_full_graphs`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/rocm.py` modified +33/-2 (35 lines); hunks: -8,6 +8,7; -41,6 +42,7; symbols: DeepseekV4ROCMAiterSparseSWAMetadata, DeepseekV41ROCMAiterMLASparseMetadataBuilder, get_cudagraph_support, DeepseekV4ROCMAiterSparseSWAMetadataBuilder
  - `tests/v1/attention/test_deepseek_v4_rocm_adaptive.py` modified +52/-17 (69 lines); hunks: -10,6 +10,10; -51,7 +55,7 @@ def _make_indexer_builder(*, adaptive: bool, capacity: int = 12):; symbols: _make_indexer_builder, test_deepseek_v4_rocm_adaptive_builders_support_varlen_full_graphs, test_deepseek_rocm_adaptive_builders_support_varlen_full_graphs
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/rocm.py
@@ -8,6 +8,7 @@
+from vllm.config import VllmConfig
@@ -41,6 +42,7 @@
+    AttentionCGSupport,
@@ -61,6 +63,7 @@
+from vllm.v1.kv_cache_interface import KVCacheSpec
@@ -285,7 +288,35 @@ class DeepseekV4ROCMAiterSparseSWAMetadata(DeepseekSparseSWAMetadata):
diff -- tests/v1/attention/test_deepseek_v4_rocm_adaptive.py
@@ -10,6 +10,10 @@
+from vllm.models.deepseek_v41.amd import rocm as v41_rocm
+from vllm.models.deepseek_v41.amd.rocm import (
+    DeepseekV41ROCMAiterMLASparseMetadataBuilder,
+)
@@ -51,7 +55,7 @@ def _make_indexer_builder(*, adaptive: bool, capacity: int = 12):
-def test_deepseek_v4_rocm_adaptive_builders_support_varlen_full_graphs():
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/rocm.py` modified +33/-2
  - tests: `tests/v1/attention/test_deepseek_v4_rocm_adaptive.py` modified +52/-17
- Risk and verification: The selected diff files include tests in `tests/v1/attention/test_deepseek_v4_rocm_adaptive.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #61763 - [CI] Pin DeepSeek-V4.1-Flash-NVFP4 eval to its FP8-Engram revision

- Link: https://github.com/vllm-project/vllm/pull/61763
- Status/date: merged / 2026-10-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/evals/gsm8k/configs/DeepSeek-V4.1-Flash-NVFP4-DSpark-TP4.yaml`; associated commits `32feecd91f4c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +3/-0, 11 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/evals/gsm8k/configs/DeepSeek-V4.1-Flash-NVFP4-DSpark-TP4.yaml` modified +3/-0 (3 lines); hunks: -7,7 +7,10 @@ min_acceptance_length: 2.5.
- Code diff details:
  - `tests/evals/gsm8k/configs/DeepSeek-V4.1-Flash-NVFP4-DSpark-TP4.yaml` modified +3/-0 (3 lines); hunks: -7,7 +7,10 @@ min_acceptance_length: 2.5
- Key code excerpts:

```diff
diff -- tests/evals/gsm8k/configs/DeepSeek-V4.1-Flash-NVFP4-DSpark-TP4.yaml
@@ -7,7 +7,10 @@ min_acceptance_length: 2.5
+# Pinned to the revision before the checkpoint stored its Engram tables as
+# MXFP4, which vLLM cannot load until #61530 lands. Unpin with #61530.
+  --revision 3431dde3247c13b5957f682b1e3c6fcae2566079
```

- Extracted files (not manually reviewed):
  - tests: `tests/evals/gsm8k/configs/DeepSeek-V4.1-Flash-NVFP4-DSpark-TP4.yaml` modified +3/-0
- Risk and verification: The selected diff files include tests in `tests/evals/gsm8k/configs/DeepSeek-V4.1-Flash-NVFP4-DSpark-TP4.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #58689 - [ROCm][DSv4.1] Disambiguate ROCm attention class names

- Link: https://github.com/vllm-project/vllm/pull/58689
- Status/date: merged / 2026-10-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/v1/attention/test_deepseek_v4_rocm_adaptive.py`, `vllm/models/deepseek_v41/amd/model.py`, `vllm/models/deepseek_v41/amd/mono_decode.py`, `vllm/models/deepseek_v41/amd/rocm.py`, `vllm/models/deepseek_v41/attention.py`; associated commits `0951fc183cc7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +86/-29, 315 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/rocm.py` modified +15/-15 (30 lines); hunks: -280,7 +280,7 @@ def _copy_ragged_to_graph_buffers(; -303,7 +303,7 @@ def get_cudagraph_support(; symbols: _copy_ragged_to_graph_buffers, DeepseekV4ROCMAiterSparseSWAMetadata, DeepseekV41ROCMAiterSparseSWAMetadata, get_cudagraph_support, touching `_copy_ragged_to_graph_buffers, DeepseekV4ROCMAiterSparseSWAMetadata, DeepseekV41ROCMAiterSparseSWAMetadata`; `vllm/models/deepseek_v41/amd/model.py` modified +11/-3 (14 lines); hunks: -141,12 +141,20 @@ def __init__(; symbols: __init__, _select_dsv4_attn_cls, touching `__init__, _select_dsv4_attn_cls`; `vllm/models/deepseek_v41/amd/mono_decode.py` modified +2/-2 (4 lines); hunks: -39,7 +39,7; -301,7 +301,7 @@ def _decode_step(layer: "DeepseekV4DecoderLayer", rows: int):; symbols: _decode_step, touching `_decode_step`; `vllm/models/deepseek_v41/attention.py` modified +1/-1 (2 lines); hunks: -646,7 +646,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/rocm.py` modified +15/-15 (30 lines); hunks: -280,7 +280,7 @@ def _copy_ragged_to_graph_buffers(; -303,7 +303,7 @@ def get_cudagraph_support(; symbols: _copy_ragged_to_graph_buffers, DeepseekV4ROCMAiterSparseSWAMetadata, DeepseekV41ROCMAiterSparseSWAMetadata, get_cudagraph_support
  - `vllm/models/deepseek_v41/amd/model.py` modified +11/-3 (14 lines); hunks: -141,12 +141,20 @@ def __init__(; symbols: __init__, _select_dsv4_attn_cls
  - `vllm/models/deepseek_v41/amd/mono_decode.py` modified +2/-2 (4 lines); hunks: -39,7 +39,7; -301,7 +301,7 @@ def _decode_step(layer: "DeepseekV4DecoderLayer", rows: int):; symbols: _decode_step
  - `vllm/models/deepseek_v41/attention.py` modified +1/-1 (2 lines); hunks: -646,7 +646,7 @@ def __init__(; symbols: __init__
  - `tests/v1/attention/test_deepseek_v4_rocm_adaptive.py` modified +2/-2 (4 lines); hunks: -67,7 +67,7 @@ def test_deepseek_rocm_adaptive_builders_support_varlen_full_g...; -126,7 +126,7 @@ def test_deepseek_v41_rocm_fixed_k_path_is_unchanged(; symbols: test_deepseek_rocm_adaptive_builders_support_varlen_full_graphs, test_deepseek_v41_rocm_fixed_k_path_is_unchanged
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/rocm.py
@@ -280,7 +280,7 @@ def _copy_ragged_to_graph_buffers(
-class DeepseekV4ROCMAiterSparseSWAMetadata(DeepseekSparseSWAMetadata):
+class DeepseekV41ROCMAiterSparseSWAMetadata(DeepseekSparseSWAMetadata):
@@ -303,7 +303,7 @@ def get_cudagraph_support(
-class DeepseekV4ROCMAiterSparseSWAMetadataBuilder(DeepseekV41SparseSWAMetadataBuilder):
+class DeepseekV41ROCMAiterSparseSWAMetadataBuilder(DeepseekV41SparseSWAMetadataBuilder):
@@ -348,7 +348,7 @@ def build(
diff -- vllm/models/deepseek_v41/amd/model.py
@@ -141,12 +141,20 @@ def __init__(
-    if backend is not None and (
-        backend is not AttentionBackendEnum.ROCM_FLASHMLA_SPARSE_DSV4
+    if backend is not None and backend not in (
+        AttentionBackendEnum.ROCM_FLASHMLA_SPARSE_DSV4,
+        AttentionBackendEnum.ROCM_FLASHMLA_SPARSE_DSV41,
-            "use ROCM_FLASHMLA_SPARSE_DSV4."
diff -- vllm/models/deepseek_v41/amd/mono_decode.py
@@ -39,7 +39,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/rocm.py` modified +15/-15; `vllm/models/deepseek_v41/amd/model.py` modified +11/-3; `vllm/models/deepseek_v41/amd/mono_decode.py` modified +2/-2; `vllm/models/deepseek_v41/attention.py` modified +1/-1
  - tests: `tests/v1/attention/test_deepseek_v4_rocm_adaptive.py` modified +2/-2
- Risk and verification: The selected diff files include tests in `tests/v1/attention/test_deepseek_v4_rocm_adaptive.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #61643 - [Bugfix][MoE] Keep routing rows during DeepSeek V4.1 decoder replay

- Link: https://github.com/vllm-project/vllm/pull/61643
- Status/date: merged / 2026-10-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v41_replay_batch.py`, `vllm/models/deepseek_v41/nvidia/model_state.py`; associated commits `d12d5460a58b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +23/-1, 45 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_deepseek_v41_replay_batch.py` modified +22/-0 (22 lines); hunks: -63,6 +63,7 @@ def state(monkeypatch):; -195,6 +196,27 @@ def test_prompt_logprobs_requests_keep_their_rows(state):; symbols: state, test_prompt_logprobs_requests_keep_their_rows, test_aux_output_requests_keep_every_routing_row, test_replay_batch_keeps_adaptive_verification_query_bound, touching `state, test_prompt_logprobs_requests_keep_their_rows, test_aux_output_requests_keep_every_routing_row`; `vllm/models/deepseek_v41/nvidia/model_state.py` modified +1/-1 (2 lines); hunks: -273,7 +273,7 @@ def add_request(self, req_index: int, new_req_data: NewReque...; symbols: add_request, prepare_inputs, touching `add_request, prepare_inputs`.
- Code diff details:
  - `tests/models/test_deepseek_v41_replay_batch.py` modified +22/-0 (22 lines); hunks: -63,6 +63,7 @@ def state(monkeypatch):; -195,6 +196,27 @@ def test_prompt_logprobs_requests_keep_their_rows(state):; symbols: state, test_prompt_logprobs_requests_keep_their_rows, test_aux_output_requests_keep_every_routing_row, test_replay_batch_keeps_adaptive_verification_query_bound
  - `vllm/models/deepseek_v41/nvidia/model_state.py` modified +1/-1 (2 lines); hunks: -273,7 +273,7 @@ def add_request(self, req_index: int, new_req_data: NewReque...; symbols: add_request, prepare_inputs
- Key code excerpts:

```diff
diff -- tests/models/test_deepseek_v41_replay_batch.py
@@ -63,6 +63,7 @@ def state(monkeypatch):
+    cfg.aux_output_config.enable_return_routed_experts = False
@@ -195,6 +196,27 @@ def test_prompt_logprobs_requests_keep_their_rows(state):
+@pytest.mark.parametrize("cg_mode", [CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE])
+def test_aux_output_requests_keep_every_routing_row(state, cg_mode):
+    """R3 needs every prefill row even when final logits only need the window."""
+    state.vllm_config.aux_output_config.enable_return_routed_experts = True
diff -- vllm/models/deepseek_v41/nvidia/model_state.py
@@ -273,7 +273,7 @@ def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
-            )
+            ) or self.vllm_config.aux_output_config.enable_return_routed_experts
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_deepseek_v41_replay_batch.py` modified +22/-0
  - runtime: `vllm/models/deepseek_v41/nvidia/model_state.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `tests/models/test_deepseek_v41_replay_batch.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #61371 - [Kernel][DSv4.1] Bump FlashMLA to the 2026.09.30 release and its interleaved V4.1 KV cache

- Link: https://github.com/vllm-project/vllm/pull/61371
- Status/date: merged / 2026-10-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/kernels/test_fused_deepseek_v4_qnorm_rope_kv_insert.py`, `vllm/models/deepseek_v4/nvidia/ops/dequant_gather_k_cutedsl.py`, `vllm/models/deepseek_v41/attention.py`, `vllm/models/deepseek_v41/common/ops/cache_utils.py`, `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py`; associated commits `f8460ef23659`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +259/-162, 757 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/attention.py` modified +22/-12 (34 lines); hunks: -122,10 +122,10 @@ def _fill_short_context_topk_indices(; -515,8 +515,8 @@ def __init__(; symbols: _fill_short_context_topk_indices, _use_v41_mxfp8_kv_record, __init__, get_kv_cache_spec, touching `_fill_short_context_topk_indices, _use_v41_mxfp8_kv_record, __init__`; `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +11/-20 (31 lines); hunks: -35,16 +35,17; -211,10 +212,8 @@ def _quantize_and_insert_k_mxfp8_kernel(; symbols: _quantize_and_insert_k_mxfp8_kernel, _dequantize_and_gather_k_mxfp8_kernel, _dequantize_and_gather_k_nvfp4_kernel, touching `_quantize_and_insert_k_mxfp8_kernel, _dequantize_and_gather_k_mxfp8_kernel, _dequantize_and_gather_k_nvfp4_kernel`; `vllm/models/deepseek_v4/nvidia/ops/dequant_gather_k_cutedsl.py` modified +11/-6 (17 lines); hunks: -51,6 +51,12 @@ def kernel(compile_key: CompileKey) -> Any:; -273,23 +279,22 @@ def host_entrypoint(; symbols: kernel, load_g2s, host_entrypoint, touching `kernel, load_g2s, host_entrypoint`; `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py` modified +7/-9 (16 lines); hunks: -239,7 +239,8 @@ def rope_quant_insert(; -390,8 +391,8 @@ def _rope_quant_insert_mxfp8_kernel(; symbols: rope_quant_insert, _rope_quant_insert_mxfp8_kernel, _rope_quant_insert_nvfp4_kernel, touching `rope_quant_insert, _rope_quant_insert_mxfp8_kernel, _rope_quant_insert_nvfp4_kernel`.
- Code diff details:
  - `vllm/models/deepseek_v41/attention.py` modified +22/-12 (34 lines); hunks: -122,10 +122,10 @@ def _fill_short_context_topk_indices(; -515,8 +515,8 @@ def __init__(; symbols: _fill_short_context_topk_indices, _use_v41_mxfp8_kv_record, __init__, get_kv_cache_spec
  - `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +11/-20 (31 lines); hunks: -35,16 +35,17; -211,10 +212,8 @@ def _quantize_and_insert_k_mxfp8_kernel(; symbols: _quantize_and_insert_k_mxfp8_kernel, _dequantize_and_gather_k_mxfp8_kernel, _dequantize_and_gather_k_nvfp4_kernel
  - `vllm/models/deepseek_v4/nvidia/ops/dequant_gather_k_cutedsl.py` modified +11/-6 (17 lines); hunks: -51,6 +51,12 @@ def kernel(compile_key: CompileKey) -> Any:; -273,23 +279,22 @@ def host_entrypoint(; symbols: kernel, load_g2s, host_entrypoint
  - `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py` modified +7/-9 (16 lines); hunks: -239,7 +239,8 @@ def rope_quant_insert(; -390,8 +391,8 @@ def _rope_quant_insert_mxfp8_kernel(; symbols: rope_quant_insert, _rope_quant_insert_mxfp8_kernel, _rope_quant_insert_nvfp4_kernel
  - `tests/kernels/test_fused_deepseek_v4_qnorm_rope_kv_insert.py` modified +2/-3 (5 lines); hunks: -525,9 +525,8 @@ def _dequant(cache_2d):; symbols: _dequant
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/attention.py
@@ -122,10 +122,10 @@ def _fill_short_context_topk_indices(
-# UE8M0 scale per 32 dims, 512 data bytes + 16 scale bytes per token, pages
-# rounded to the kernel's 512 B TMA stride -- only in its SM100 sparse-decode
-# kernels. Every other arch keeps the V4 record: 448 fp8 NoPE + 64 bf16 RoPE
-# plus 7 UE8M0 scales of 64 dims and a pad byte (584 B, 576 B pages).
+# UE8M0 scale per 32 dims, each token's 512 data bytes followed by its 16 scale
+# bytes -- only in its SM100 sparse-decode kernels. Every other arch keeps the
diff -- vllm/models/deepseek_v41/common/ops/cache_utils.py
@@ -35,16 +35,17 @@
-# Per-token byte width of the two paged fp8 records. Both put a page's whole
-# data region ahead of its whole scale region, so ``k_cache.shape[-1]`` -- the
+# Per-token byte width of the paged records; ``k_cache.shape[-1]`` -- the
-#                 dims each plus a pad byte.
+#                 dims each plus a pad byte. A page puts its whole data region
+#                 ahead of its whole scale region.
diff -- vllm/models/deepseek_v4/nvidia/ops/dequant_gather_k_cutedsl.py
@@ -51,6 +51,12 @@ def kernel(compile_key: CompileKey) -> Any:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/attention.py` modified +22/-12; `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +11/-20; `vllm/models/deepseek_v4/nvidia/ops/dequant_gather_k_cutedsl.py` modified +11/-6; `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py` modified +7/-9
  - tests: `tests/kernels/test_fused_deepseek_v4_qnorm_rope_kv_insert.py` modified +2/-3
- Risk and verification: The selected diff files include tests in `tests/kernels/test_fused_deepseek_v4_qnorm_rope_kv_insert.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #58872 - [Perf][DSv4.1] Split fused_wqa_wkv by token across TP ranks on SM90

- Link: https://github.com/vllm-project/vllm/pull/58872
- Status/date: merged / 2026-10-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/attention.py`, `vllm/models/deepseek_v41/nvidia/model.py`; associated commits `05ad0a8ace9b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +32/-1, 83 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/model.py` modified +17/-0 (17 lines); hunks: -16,6 +16,7; -255,6 +256,21 @@ def _use_sequence_parallel(vllm_config: VllmConfig) -> bool:; symbols: _use_sequence_parallel, _shard_fused_wqa_wkv, maybe_init_gemm_rs, __init__, touching `_use_sequence_parallel, _shard_fused_wqa_wkv, maybe_init_gemm_rs`; `vllm/models/deepseek_v41/attention.py` modified +15/-1 (16 lines); hunks: -27,7 +27,11; -82,6 +86,10; symbols: _replace_layer_index, __init__, prepare_indexer, _fused_wqa_wkv_gemm, touching `_replace_layer_index, __init__, prepare_indexer`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +17/-0 (17 lines); hunks: -16,6 +16,7; -255,6 +256,21 @@ def _use_sequence_parallel(vllm_config: VllmConfig) -> bool:; symbols: _use_sequence_parallel, _shard_fused_wqa_wkv, maybe_init_gemm_rs, __init__
  - `vllm/models/deepseek_v41/attention.py` modified +15/-1 (16 lines); hunks: -27,7 +27,11; -82,6 +86,10; symbols: _replace_layer_index, __init__, prepare_indexer, _fused_wqa_wkv_gemm
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/model.py
@@ -16,6 +16,7 @@
+    get_tp_group,
@@ -255,6 +256,21 @@ def _use_sequence_parallel(vllm_config: VllmConfig) -> bool:
+def _shard_fused_wqa_wkv(vllm_config: VllmConfig) -> bool:
+    """Whether large batches shard fused_wqa_wkv by token and all-gather the output."""
+    ca_comm = getattr(get_tp_group().device_communicator, "ca_comm", None)
+    return (
diff -- vllm/models/deepseek_v41/attention.py
@@ -27,7 +27,11 @@
-from vllm.models.common.ops.sequence_parallel import sp_reduce_scatter
+from vllm.models.common.ops.sequence_parallel import (
+    sp_all_gather,
+    sp_reduce_scatter,
+    sp_shard,
+)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/model.py` modified +17/-0; `vllm/models/deepseek_v41/attention.py` modified +15/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/nvidia/model.py`, `vllm/models/deepseek_v41/attention.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #59857 - [Feature][PCP] Add DeepSeek-V4.1-Flash support

- Link: https://github.com/vllm-project/vllm/pull/59857
- Status/date: merged / 2026-10-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v41_pcp.py`, `vllm/models/deepseek_v41/amd/model.py`, `vllm/models/deepseek_v41/attention.py`, `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py`, `vllm/models/deepseek_v41/compressor.py` and 9 files; associated commits `fa75d3456d60`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +873/-37, 1444 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py` modified +84/-13 (97 lines); hunks: -30,6 +30,8 @@ def fused_save_compress_norm(; -58,6 +60,11 @@ def fused_save_compress_norm(; symbols: fused_save_compress_norm, touching `fused_save_compress_norm`; `vllm/models/deepseek_v41/compressor.py` modified +92/-3 (95 lines); hunks: -8,13 +8,15; -36,6 +38,10 @@ def __init__(self):; symbols: __init__, get_name, supports_pcp, get_supported_kernel_block_sizes, touching `__init__, get_name, supports_pcp`; `tests/models/test_deepseek_v41_pcp.py` added +66/-0 (66 lines); hunks: -0,0 +1,66; symbols: test_pcp_gathers_routing_ids_once_after_local_input_preparation, touching `test_pcp_gathers_routing_ids_once_after_local_input_preparation`; `vllm/models/deepseek_v41/attention.py` modified +53/-8 (61 lines); hunks: -49,7 +49,7; -289,6 +289,7 @@ def __init__(; symbols: __init__, project_query_and_cache_kv, prepare_indexer, touching `__init__, project_query_and_cache_kv, prepare_indexer`.
- Code diff details:
  - `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py` modified +84/-13 (97 lines); hunks: -30,6 +30,8 @@ def fused_save_compress_norm(; -58,6 +60,11 @@ def fused_save_compress_norm(; symbols: fused_save_compress_norm
  - `vllm/models/deepseek_v41/compressor.py` modified +92/-3 (95 lines); hunks: -8,13 +8,15; -36,6 +38,10 @@ def __init__(self):; symbols: __init__, get_name, supports_pcp, get_supported_kernel_block_sizes
  - `tests/models/test_deepseek_v41_pcp.py` added +66/-0 (66 lines); hunks: -0,0 +1,66; symbols: test_pcp_gathers_routing_ids_once_after_local_input_preparation
  - `vllm/models/deepseek_v41/attention.py` modified +53/-8 (61 lines); hunks: -49,7 +49,7; -289,6 +289,7 @@ def __init__(; symbols: __init__, project_query_and_cache_kv, prepare_indexer
  - `vllm/models/deepseek_v41/sparse_mla.py` modified +44/-1 (45 lines); hunks: -9,6 +9,7; -24,6 +25,7; symbols: DeepseekV41SparseSWAMetadataBuilder, __init__, build, DeepseekV4SparseMLABackend
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py
@@ -30,6 +30,8 @@ def fused_save_compress_norm(
+    prev_rows: torch.Tensor | None = None,
+    prev_row_indices: torch.Tensor | None = None,
@@ -58,6 +60,11 @@ def fused_save_compress_norm(
+        prev_rows: FP32 [rows, 1024] rows gathered from all PCP ranks (CR2). A
+            chunk reads its predecessor here where ``prev_row_indices`` is set,
+            and the ring is left to ``save_ring_rows``.
diff -- vllm/models/deepseek_v41/compressor.py
@@ -8,13 +8,15 @@
+from vllm.distributed import get_pcp_group
+    save_ring_rows,
@@ -36,6 +38,10 @@ def __init__(self):
+    @classmethod
+    def supports_pcp(cls) -> bool:
+        return True
diff -- tests/models/test_deepseek_v41_pcp.py
@@ -0,0 +1,66 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py` modified +84/-13; `vllm/models/deepseek_v41/compressor.py` modified +92/-3; `vllm/models/deepseek_v41/attention.py` modified +53/-8; `vllm/models/deepseek_v41/sparse_mla.py` modified +44/-1; `vllm/models/deepseek_v41/nvidia/model.py` modified +34/-0; `vllm/models/deepseek_v41/nvidia/model_state.py` modified +13/-5
  - tests: `tests/models/test_deepseek_v41_pcp.py` added +66/-0
- Risk and verification: The selected diff files include tests in `tests/models/test_deepseek_v41_pcp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #61960 - [CI][ROCm][Bugfix] DeepSeek V4.1: don't pass expert intermediate padding to AITER

- Link: https://github.com/vllm-project/vllm/pull/61960
- Status/date: merged / 2026-10-17
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v4/amd/model.py`, `vllm/models/deepseek_v41/amd/model.py`; associated commits `a0e7137c4bb9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +8/-0, 29 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v4/amd/model.py` modified +4/-0 (4 lines); hunks: -578,6 +578,9 @@ def _validate_aiter_mega_moe_config(vllm_config: VllmConfig)...; -726,6 +729,7 @@ def __init__(; symbols: _validate_aiter_mega_moe_config, DeepseekV4MoE, __init__, touching `_validate_aiter_mega_moe_config, DeepseekV4MoE, __init__`; `vllm/models/deepseek_v41/amd/model.py` modified +4/-0 (4 lines); hunks: -77,6 +77,10; symbols: DeepseekV4MoE, __init__, touching `DeepseekV4MoE, __init__`.
- Code diff details:
  - `vllm/models/deepseek_v4/amd/model.py` modified +4/-0 (4 lines); hunks: -578,6 +578,9 @@ def _validate_aiter_mega_moe_config(vllm_config: VllmConfig)...; -726,6 +729,7 @@ def __init__(; symbols: _validate_aiter_mega_moe_config, DeepseekV4MoE, __init__
  - `vllm/models/deepseek_v41/amd/model.py` modified +4/-0 (4 lines); hunks: -77,6 +77,10; symbols: DeepseekV4MoE, __init__
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v4/amd/model.py
@@ -578,6 +578,9 @@ def _validate_aiter_mega_moe_config(vllm_config: VllmConfig) -> None:
+    # None: use the padding vLLM added.
+    experts_intermediate_pad: int | None = None
@@ -726,6 +729,7 @@ def __init__(
+            intermediate_pad=self.experts_intermediate_pad,
diff -- vllm/models/deepseek_v41/amd/model.py
@@ -77,6 +77,10 @@
+    # TODO: revert once https://github.com/ROCm/aiter/pull/6598 is in the
+    # pinned AITER; with the padding set, its FlyDSL MoE can output NaN.
+    experts_intermediate_pad = 0
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v4/amd/model.py` modified +4/-0; `vllm/models/deepseek_v41/amd/model.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v4/amd/model.py`, `vllm/models/deepseek_v41/amd/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #58857 - [Model] DeepSeek-V4/V4.1 VL: stream language-model weights instead of sorting the checkpoint

- Link: https://github.com/vllm-project/vllm/pull/58857
- Status/date: merged / 2026-10-17
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v4/common/vl_model.py`, `vllm/models/deepseek_v41/nvidia/vl_model.py`; associated commits `026f6ab26893`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +103/-8, 148 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v4/common/vl_model.py` modified +19/-1 (20 lines); hunks: -79,6 +79,24 @@ def _make_deepseek_v4_vl_weights_mapper(; -334,7 +352,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: _make_deepseek_v4_vl_weights_mapper, stream_language_model_first, load_weights, touching `_make_deepseek_v4_vl_weights_mapper, stream_language_model_first, load_weights`; `vllm/models/deepseek_v41/nvidia/vl_model.py` modified +4/-6 (10 lines); hunks: -41,6 +41,7; -317,12 +318,9 @@ def get_mtp_target_hidden_states(self) -> torch.Tensor | None:; symbols: get_mtp_target_hidden_states, load_weights, touching `get_mtp_target_hidden_states, load_weights`.
- Code diff details:
  - `vllm/models/deepseek_v4/common/vl_model.py` modified +19/-1 (20 lines); hunks: -79,6 +79,24 @@ def _make_deepseek_v4_vl_weights_mapper(; -334,7 +352,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: _make_deepseek_v4_vl_weights_mapper, stream_language_model_first, load_weights
  - `vllm/models/deepseek_v41/nvidia/vl_model.py` modified +4/-6 (10 lines); hunks: -41,6 +41,7; -317,12 +318,9 @@ def get_mtp_target_hidden_states(self) -> torch.Tensor | None:; symbols: get_mtp_target_hidden_states, load_weights
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v4/common/vl_model.py
@@ -79,6 +79,24 @@ def _make_deepseek_v4_vl_weights_mapper(
+def stream_language_model_first(
+    weights: Iterable[tuple[str, torch.Tensor]],
+) -> Iterable[tuple[str, torch.Tensor]]:
+    """Yield ``language_model.*`` weights as they arrive, then the rest.
+    Keeps the language model's weights in one contiguous group without
+    materializing the stream. Deferred weights are cloned so they do not keep
diff -- vllm/models/deepseek_v41/nvidia/vl_model.py
@@ -41,6 +41,7 @@
+from vllm.models.deepseek_v4.common.vl_model import stream_language_model_first
@@ -317,12 +318,9 @@ def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
-        # Map HF names into this wrapper's namespace up front and sort, so
-        # the "language_model." group reaches the child loader as one
-        # contiguous block (AutoWeightsLoader delegates per contiguous group,
-        # and the child's load_weights finalizes fused expert weights, which
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v4/common/vl_model.py` modified +19/-1; `vllm/models/deepseek_v41/nvidia/vl_model.py` modified +4/-6
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v4/common/vl_model.py`, `vllm/models/deepseek_v41/nvidia/vl_model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #62179 - [Doc] Sync DeepSeek-V4.1-Flash recipe with vllm-project/recipes#1136, #1137

- Link: https://github.com/vllm-project/vllm/pull/62179
- Status/date: merged / 2026-10-17
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; associated commits `21e09ea95926`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +141/-30, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +141/-30 (171 lines).
- Code diff details:
  - `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +141/-30 (171 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +141/-30
- Risk and verification: The matched documentation or recipe is in `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #62131 - [ROCm][Perf][DSv4.1] Mono decode for the DSpark draft layers

- Link: https://github.com/vllm-project/vllm/pull/62131
- Status/date: merged / 2026-10-19
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_dsv41_mono_decode.py`, `vllm/models/deepseek_v41/amd/mono/README.md`, `vllm/models/deepseek_v41/amd/mono/attention/front.py`, `vllm/models/deepseek_v41/amd/mono/layer.py`, `vllm/models/deepseek_v41/amd/mono/runner.py` and 6 files; associated commits `e719b41e2233`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +251/-56, 607 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/mono_decode.py` modified +95/-22 (117 lines); hunks: -13,9 +13,10; -47,17 +48,41; symbols: _mono_runner, MonoDecodeLayer, __init__, touching `_mono_runner, MonoDecodeLayer, __init__`; `vllm/models/deepseek_v41/amd/mono/layer.py` modified +52/-12 (64 lines); hunks: -25,15 +25,15; -64,21 +64,49 @@ class MonoBuild:; symbols: MonoBuild, _moe_key, _front_key, _symbol_params, touching `MonoBuild, _moe_key, _front_key`; `vllm/models/deepseek_v41/amd/mono/runner.py` modified +44/-16 (60 lines); hunks: -22,7 +22,7; -35,7 +35,7; symbols: MonoLayerWeights, check, DSV41MonoLayer, __init__, touching `MonoLayerWeights, check, DSV41MonoLayer`; `tests/models/test_dsv41_mono_decode.py` modified +53/-3 (56 lines); hunks: -22,9 +22,10; -86,6 +87,7 @@ def _run(; symbols: _Runner, __init__, forward, first_pre_mix, touching `_Runner, __init__, forward`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/mono_decode.py` modified +95/-22 (117 lines); hunks: -13,9 +13,10; -47,17 +48,41; symbols: _mono_runner, MonoDecodeLayer, __init__
  - `vllm/models/deepseek_v41/amd/mono/layer.py` modified +52/-12 (64 lines); hunks: -25,15 +25,15; -64,21 +64,49 @@ class MonoBuild:; symbols: MonoBuild, _moe_key, _front_key, _symbol_params
  - `vllm/models/deepseek_v41/amd/mono/runner.py` modified +44/-16 (60 lines); hunks: -22,7 +22,7; -35,7 +35,7; symbols: MonoLayerWeights, check, DSV41MonoLayer, __init__
  - `tests/models/test_dsv41_mono_decode.py` modified +53/-3 (56 lines); hunks: -22,9 +22,10; -86,6 +87,7 @@ def _run(; symbols: _Runner, __init__, forward, first_pre_mix
  - `vllm/models/deepseek_v41/amd/mono/attention/front.py` modified +4/-2 (6 lines); hunks: -106,6 +106,7 @@ class FrontBuild:; -202,8 +203,8 @@ def stage_kt(c, t):; symbols: FrontBuild, plus, stage_kt, front_context
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/mono_decode.py
@@ -13,9 +13,10 @@
-a whole layer also needs causal SWA windows. Anything else runs the layer as
-before; the paths share every tensor at the layer boundary, so they interleave
-freely.
+a whole layer also needs its SWA rows as the kernels read them (causal windows;
+for the DSpark draft's layers, the block's non-causal rows). Anything else runs
+the layer as before; the paths share every tensor at the layer boundary, so they
diff -- vllm/models/deepseek_v41/amd/mono/layer.py
@@ -25,15 +25,15 @@
-from .attention.plan import HIDDEN, Dims, back_scratch, front_scratch
+from .attention.plan import HIDDEN, WINDOW, Dims, back_scratch, front_scratch
-from .stages.moe_shape import SORT_NETS, MoeBuild, route_shape
+from .stages.moe_shape import EXPERTS, SORT_NETS, TOPK, MoeBuild, route_shape
@@ -64,21 +64,49 @@ class MonoBuild:
+    # a layer of the DSpark draft: its routed experts and top-k, the FP4 groups
diff -- vllm/models/deepseek_v41/amd/mono/runner.py
@@ -22,7 +22,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/mono_decode.py` modified +95/-22; `vllm/models/deepseek_v41/amd/mono/layer.py` modified +52/-12; `vllm/models/deepseek_v41/amd/mono/runner.py` modified +44/-16; `vllm/models/deepseek_v41/amd/mono/attention/front.py` modified +4/-2; `vllm/models/deepseek_v41/amd/mono/README.md` modified +3/-1
  - tests: `tests/models/test_dsv41_mono_decode.py` modified +53/-3
- Risk and verification: The selected diff files include tests in `tests/models/test_dsv41_mono_decode.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #62269 - [Bugfix][DSv4.1] Keep the Engram all-to-all buffers in one allocator

- Link: https://github.com/vllm-project/vllm/pull/62269
- Status/date: merged / 2026-10-19
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/common/engram.py`; associated commits `ed871c91c749`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +4/-1, 19 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/common/engram.py` modified +4/-1 (5 lines); hunks: -1410,6 +1410,9 @@ def __init__(self, layers: list["Engram"], max_tokens: int...; -1477,7 +1480,7 @@ def _stage(self, hashes: torch.Tensor, slot: int, peer: bo...; symbols: __init__, _stage, touching `__init__, _stage`.
- Code diff details:
  - `vllm/models/deepseek_v41/common/engram.py` modified +4/-1 (5 lines); hunks: -1410,6 +1410,9 @@ def __init__(self, layers: list["Engram"], max_tokens: int...; -1477,7 +1480,7 @@ def _stage(self, hashes: torch.Tensor, slot: int, peer: bo...; symbols: __init__, _stage
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/common/engram.py
@@ -1410,6 +1410,9 @@ def __init__(self, layers: list["Engram"], max_tokens: int) -> None:
+        # Same allocator as the send buffer: NCCL hangs this all-to-all when its
+        # buffers mix the cumem pool and the caching allocator.
+        self.exchanged_rows = torch.empty_like(self.packed_rows)
@@ -1477,7 +1480,7 @@ def _stage(self, hashes: torch.Tensor, slot: int, peer: bool) -> None:
-            sent, rows = rows, torch.empty_like(rows)
+            sent, rows = rows, self.exchanged_rows[: rows.shape[0]]
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/common/engram.py` modified +4/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/common/engram.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #60792 - [Bugfix][Frontend] Align DeepSeek V4.1 images with rendered content

- Link: https://github.com/vllm-project/vllm/pull/60792
- Status/date: merged / 2026-10-19
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tokenizers_/test_deepseek_v41.py`, `vllm/renderers/deepseek_v4.py`, `vllm/tokenizers/deepseek_v41.py`, `vllm/tokenizers/deepseek_v41_encoding.py`; associated commits `3c8245b73dbc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +159/-18, 304 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tokenizers_/test_deepseek_v41.py` modified +104/-0 (104 lines); hunks: -1,15 +1,23; -185,3 +193,99 @@ def image_part(color):; symbols: image_part, test_unsupported_media_is_a_request_error, render_with_media, run, touching `image_part, test_unsupported_media_is_a_request_error, render_with_media`; `vllm/tokenizers/deepseek_v41_encoding.py` modified +20/-1 (21 lines); hunks: -89,6 +89,7 @@ def merge_tool_messages(messages: List[Dict[str, Any]]) -> Lis...; -107,7 +108,13 @@ def merge_tool_messages(messages: List[Dict[str, Any]]) ->...; symbols: merge_tool_messages, render_message, encode_messages, touching `merge_tool_messages, render_message, encode_messages`; `vllm/tokenizers/deepseek_v41.py` modified +6/-0 (6 lines); hunks: -21,7 +21,9 @@ def _normalize_messages(; -36,6 +38,8 @@ def _normalize_messages(; symbols: _normalize_messages, apply_chat_template, touching `_normalize_messages, apply_chat_template`; `vllm/renderers/deepseek_v4.py` modified +28/-16 (44 lines); hunks: -34,7 +34,23 @@ def __init__(; -52,19 +68,13 @@ def render_messages(; symbols: __init__, _apply_chat_template, _build_prompt, render_completion_suffix, touching `__init__, _apply_chat_template, _build_prompt`.
- Code diff details:
  - `tests/tokenizers_/test_deepseek_v41.py` modified +104/-0 (104 lines); hunks: -1,15 +1,23; -185,3 +193,99 @@ def image_part(color):; symbols: image_part, test_unsupported_media_is_a_request_error, render_with_media, run
  - `vllm/tokenizers/deepseek_v41_encoding.py` modified +20/-1 (21 lines); hunks: -89,6 +89,7 @@ def merge_tool_messages(messages: List[Dict[str, Any]]) -> Lis...; -107,7 +108,13 @@ def merge_tool_messages(messages: List[Dict[str, Any]]) ->...; symbols: merge_tool_messages, render_message, encode_messages
  - `vllm/tokenizers/deepseek_v41.py` modified +6/-0 (6 lines); hunks: -21,7 +21,9 @@ def _normalize_messages(; -36,6 +38,8 @@ def _normalize_messages(; symbols: _normalize_messages, apply_chat_template
  - `vllm/renderers/deepseek_v4.py` modified +28/-16 (44 lines); hunks: -34,7 +34,23 @@ def __init__(; -52,19 +68,13 @@ def render_messages(; symbols: __init__, _apply_chat_template, _build_prompt, render_completion_suffix
- Key code excerpts:

```diff
diff -- tests/tokenizers_/test_deepseek_v41.py
@@ -1,15 +1,23 @@
+import asyncio
+from types import SimpleNamespace
+from typing import cast
+from vllm.renderers.chat_utils import BaseMultiModalItemTracker
+from vllm.renderers.deepseek_v4 import DeepseekV4Renderer
+from vllm.renderers.params import ChatParams
diff -- vllm/tokenizers/deepseek_v41_encoding.py
@@ -89,6 +89,7 @@ def merge_tool_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
+                "_image_indices": msg.get("_image_indices", []),
@@ -107,7 +108,13 @@ def merge_tool_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
-                content_blocks = [{"type": "text", "text": msg.get("content", "")}]
+                content_blocks = [
+                    {
+                        "type": "text",
diff -- vllm/tokenizers/deepseek_v41.py
@@ -21,7 +21,9 @@ def _normalize_messages(
```

- Extracted files (not manually reviewed):
  - tests: `tests/tokenizers_/test_deepseek_v41.py` modified +104/-0
  - runtime: `vllm/tokenizers/deepseek_v41_encoding.py` modified +20/-1; `vllm/tokenizers/deepseek_v41.py` modified +6/-0; `vllm/renderers/deepseek_v4.py` modified +28/-16
- Risk and verification: The selected diff files include tests in `tests/tokenizers_/test_deepseek_v41.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #62183 - [Feature][PCP] Support APC and encoder-side SWA bounded replay for DeepSeek-V4.1-Flash

- Link: https://github.com/vllm-project/vllm/pull/62183
- Status/date: merged / 2026-10-19
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v41_replay_batch.py`, `tests/models/test_deepseek_v41_replay_start.py`, `vllm/models/deepseek_v41/attention.py`, `vllm/models/deepseek_v41/nvidia/model.py`, `vllm/models/deepseek_v41/nvidia/model_state.py`; associated commits `fc47cc8fff82`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +31/-16, 131 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/model_state.py` modified +19/-9 (28 lines); hunks: -10,7 +10,7; -200,23 +200,22 @@ def __init__(; symbols: __init__, prepare_attn, touching `__init__, prepare_attn`; `vllm/models/deepseek_v41/nvidia/model.py` modified +6/-3 (9 lines); hunks: -703,13 +703,16 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, touching `__init__`; `vllm/models/deepseek_v41/attention.py` modified +3/-4 (7 lines); hunks: -546,12 +546,11 @@ def __init__(; symbols: __init__, touching `__init__`; `tests/models/test_deepseek_v41_replay_batch.py` modified +2/-0 (2 lines); hunks: -66,6 +66,7 @@ def state(monkeypatch):; -374,6 +375,7 @@ def launch(*args, **kwargs):; symbols: state, launch, touching `state, launch`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/model_state.py` modified +19/-9 (28 lines); hunks: -10,7 +10,7; -200,23 +200,22 @@ def __init__(; symbols: __init__, prepare_attn
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +6/-3 (9 lines); hunks: -703,13 +703,16 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
  - `vllm/models/deepseek_v41/attention.py` modified +3/-4 (7 lines); hunks: -546,12 +546,11 @@ def __init__(; symbols: __init__
  - `tests/models/test_deepseek_v41_replay_batch.py` modified +2/-0 (2 lines); hunks: -66,6 +66,7 @@ def state(monkeypatch):; -374,6 +375,7 @@ def launch(*args, **kwargs):; symbols: state, launch
  - `tests/models/test_deepseek_v41_replay_start.py` modified +1/-0 (1 lines); hunks: -44,6 +44,7 @@ def state(monkeypatch):; symbols: state
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/model_state.py
@@ -10,7 +10,7 @@
-from vllm.distributed.parallel_state import get_dp_group, get_pp_group
+from vllm.distributed.parallel_state import get_dp_group, get_pcp_group, get_pp_group
@@ -200,23 +200,22 @@ def __init__(
+        self.pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
+        max_local_reqs = self.max_num_reqs * (2 if self.pcp_size > 1 else 1)
-            max_num_reqs = self.max_num_reqs
diff -- vllm/models/deepseek_v41/nvidia/model.py
@@ -703,13 +703,16 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-            or vllm_config.cache_config.enable_prefix_caching
+            or (
+                vllm_config.cache_config.enable_prefix_caching
+                and not vllm_config.cache_config.swa_bounded_replay
+            )
-                "microbatching, speculative decoding, KV transfer, prefix "
diff -- vllm/models/deepseek_v41/attention.py
@@ -546,12 +546,11 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/model_state.py` modified +19/-9; `vllm/models/deepseek_v41/nvidia/model.py` modified +6/-3; `vllm/models/deepseek_v41/attention.py` modified +3/-4
  - tests: `tests/models/test_deepseek_v41_replay_batch.py` modified +2/-0; `tests/models/test_deepseek_v41_replay_start.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/models/test_deepseek_v41_replay_batch.py`, `tests/models/test_deepseek_v41_replay_start.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #60118 - [Perf][DSv4.1] MegaAttn: wo_a writes wo_b's MXFP8 input

- Link: https://github.com/vllm-project/vllm/pull/60118
- Status/date: merged / 2026-10-19
- Trace source: `git log --name-only -- <model-files>` found it through `tests/kernels/test_dsv41_mega_attn_layouts.py`, `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py`; associated commits `018f5ff71aa9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +110/-7, 180 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` modified +34/-5 (39 lines); hunks: -16,6 +16,7; -37,14 +38,15; symbols: _o_proj, _can_quantize_o_proj, touching `_o_proj, _can_quantize_o_proj`; `tests/kernels/test_dsv41_mega_attn_layouts.py` modified +73/-0 (73 lines); hunks: -7,6 +7,9; -18,6 +21,7; symbols: test_permuted_wo_a_consumes_fused_output, test_quantized_o_proj_matches_quantized_bf16, ue8m0_near_one, wo_b, touching `test_permuted_wo_a_consumes_fused_output, test_quantized_o_proj_matches_quantized_bf16, ue8m0_near_one`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` modified +34/-5 (39 lines); hunks: -16,6 +16,7; -37,14 +38,15; symbols: _o_proj, _can_quantize_o_proj
  - `tests/kernels/test_dsv41_mega_attn_layouts.py` modified +73/-0 (73 lines); hunks: -7,6 +7,9; -18,6 +21,7; symbols: test_permuted_wo_a_consumes_fused_output, test_quantized_o_proj_matches_quantized_bf16, ue8m0_near_one, wo_b
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py
@@ -16,6 +16,7 @@
+from functools import cached_property
@@ -37,14 +38,15 @@
+from vllm.models.deepseek_v41.common.ops.query_quant import can_fuse_query_quant
-from vllm.utils.math_utils import round_up
+from vllm.utils.math_utils import cdiv, round_up
@@ -221,19 +223,46 @@ def _o_proj(
diff -- tests/kernels/test_dsv41_mega_attn_layouts.py
@@ -7,6 +7,9 @@
+from types import SimpleNamespace
+import pytest
@@ -18,6 +21,7 @@
+from vllm.platforms import current_platform
@@ -77,3 +81,72 @@ def test_permuted_wo_a_consumes_fused_output():
+@pytest.mark.skipif(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` modified +34/-5
  - tests: `tests/kernels/test_dsv41_mega_attn_layouts.py` modified +73/-0
- Risk and verification: The selected diff files include tests in `tests/kernels/test_dsv41_mega_attn_layouts.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #62200 - [Bugfix][Rust Frontend] Match DeepSeek-V4.1 renderer to the 1017 reference encoding

- Link: https://github.com/vllm-project/vllm/pull/62200
- Status/date: merged / 2026-10-19
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/chat/src/renderer/deepseek_v41/tests.rs`; associated commits `2cea89382186`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 2 files, +128/-7, 163 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/chat/src/renderer/deepseek_v41/tests.rs` modified +73/-0 (73 lines); hunks: -154,6 +154,79 @@ fn media_order_excludes_dropped_historical_developer_conten....
- Code diff details:
  - `rust/src/chat/src/renderer/deepseek_v41/tests.rs` modified +73/-0 (73 lines); hunks: -154,6 +154,79 @@ fn media_order_excludes_dropped_historical_developer_conten...
- Key code excerpts:

```diff
diff -- rust/src/chat/src/renderer/deepseek_v41/tests.rs
@@ -154,6 +154,79 @@ fn media_order_excludes_dropped_historical_developer_content() {
+#[test]
+fn drop_thinking_keeps_current_turn_across_tool_results() {
+    let mut messages = vec![
+        ChatMessage::user("q1"),
+        ChatMessage::assistant_blocks(vec![
+            AssistantContentBlock::Reasoning { text: "r1".into() },
```

- Extracted files (not manually reviewed):
  - other: `rust/src/chat/src/renderer/deepseek_v41/tests.rs` modified +73/-0
- Risk and verification: No explicit test appears among the selected files; future edits should add or run model loading, short generation, and parser/multimodal regression checks.

### PR #62199 - [Bugfix][Frontend] Match DeepSeek-V4.1 encoder to the 1017 reference encoding

- Link: https://github.com/vllm-project/vllm/pull/62199
- Status/date: merged / 2026-10-19
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tokenizers_/fixtures/deepseek_v41/test_input_1.json`, `tests/tokenizers_/fixtures/deepseek_v41/test_input_2.json`, `tests/tokenizers_/fixtures/deepseek_v41/test_input_3.json`, `tests/tokenizers_/fixtures/deepseek_v41/test_input_4.json`, `tests/tokenizers_/fixtures/deepseek_v41/test_input_5.json` and 13 files; associated commits `ddefe40e16dd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +417/-11, 508 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tokenizers_/fixtures/deepseek_v41/test_input_3.json` added +93/-0 (93 lines); hunks: -0,0 +1,93; `tests/tokenizers_/fixtures/deepseek_v41/test_input_1.json` added +82/-0 (82 lines); hunks: -0,0 +1,82; `tests/tokenizers_/test_deepseek_v41.py` modified +74/-6 (80 lines); hunks: -17,6 +17,7; -28,16 +29,83 @@ def render(messages, **kwargs):; symbols: render, tool_call, test_reference_encoder_fixtures, test_drop_thinking_keeps_current_turn_across_tool_results, touching `render, tool_call, test_reference_encoder_fixtures`; `tests/tokenizers_/fixtures/deepseek_v41/test_input_5.json` added +39/-0 (39 lines); hunks: -0,0 +1,39.
- Code diff details:
  - `tests/tokenizers_/fixtures/deepseek_v41/test_input_3.json` added +93/-0 (93 lines); hunks: -0,0 +1,93
  - `tests/tokenizers_/fixtures/deepseek_v41/test_input_1.json` added +82/-0 (82 lines); hunks: -0,0 +1,82
  - `tests/tokenizers_/test_deepseek_v41.py` modified +74/-6 (80 lines); hunks: -17,6 +17,7; -28,16 +29,83 @@ def render(messages, **kwargs):; symbols: render, tool_call, test_reference_encoder_fixtures, test_drop_thinking_keeps_current_turn_across_tool_results
  - `tests/tokenizers_/fixtures/deepseek_v41/test_input_5.json` added +39/-0 (39 lines); hunks: -0,0 +1,39
  - `tests/tokenizers_/fixtures/deepseek_v41/test_output_3.txt` added +35/-0 (35 lines); hunks: -0,0 +1,35
- Key code excerpts:

```diff
diff -- tests/tokenizers_/fixtures/deepseek_v41/test_input_3.json
@@ -0,0 +1,93 @@
+[
+  {
+    "role": "system",
+    "content": "该助手为DeepSeek，由深度求索公司创造。"
+  },
+  {
diff -- tests/tokenizers_/fixtures/deepseek_v41/test_input_1.json
@@ -0,0 +1,82 @@
+{
+    "thinking_mode": "thinking",
+    "tools": [
+        {
+            "type": "function",
+            "function": {
diff -- tests/tokenizers_/test_deepseek_v41.py
@@ -17,6 +17,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/tokenizers_/fixtures/deepseek_v41/test_input_3.json` added +93/-0; `tests/tokenizers_/fixtures/deepseek_v41/test_input_1.json` added +82/-0; `tests/tokenizers_/test_deepseek_v41.py` modified +74/-6; `tests/tokenizers_/fixtures/deepseek_v41/test_input_5.json` added +39/-0; `tests/tokenizers_/fixtures/deepseek_v41/test_output_3.txt` added +35/-0; `tests/tokenizers_/fixtures/deepseek_v41/test_input_4.json` added +28/-0
  - runtime: `vllm/tokenizers/deepseek_v41.py` modified +15/-1
- Risk and verification: The selected diff files include tests in `tests/tokenizers_/fixtures/deepseek_v41/test_input_3.json`, `tests/tokenizers_/fixtures/deepseek_v41/test_input_1.json`, `tests/tokenizers_/test_deepseek_v41.py`, `tests/tokenizers_/fixtures/deepseek_v41/test_input_5.json`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #62208 - [Bugfix][DeepSeek V4.1] Inject Engram at pipeline stage entry

- Link: https://github.com/vllm-project/vllm/pull/62208
- Status/date: merged / 2026-10-19
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v41_pipeline.py`, `vllm/models/deepseek_v41/nvidia/model.py`; associated commits `8a1c02efca9b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +78/-1, 98 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_deepseek_v41_pipeline.py` added +70/-0 (70 lines); hunks: -0,0 +1,70; symbols: test_stage_entry_injects_engram_before_mhc_pre, StopAfterMhcPre, Engram, __call__, touching `test_stage_entry_injects_engram_before_mhc_pre, StopAfterMhcPre, Engram`; `vllm/models/deepseek_v41/nvidia/model.py` modified +6/-0 (6 lines); hunks: -542,6 +542,12 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `tests/models/test_deepseek_v41_pipeline.py` added +70/-0 (70 lines); hunks: -0,0 +1,70; symbols: test_stage_entry_injects_engram_before_mhc_pre, StopAfterMhcPre, Engram, __call__
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +6/-0 (6 lines); hunks: -542,6 +542,12 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- tests/models/test_deepseek_v41_pipeline.py
@@ -0,0 +1,70 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from importlib import import_module
+from types import SimpleNamespace
+import pytest
+import torch
diff -- vllm/models/deepseek_v41/nvidia/model.py
@@ -542,6 +542,12 @@ def forward(
+                if self.engram is not None and engram_hashes is not None:
+                    residual = self.engram(
+                        residual,
+                        engram_hashes[:, self.engram.layer_hash_index],
+                        engram_mask,
+                    )
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_deepseek_v41_pipeline.py` added +70/-0
  - runtime: `vllm/models/deepseek_v41/nvidia/model.py` modified +6/-0
- Risk and verification: The selected diff files include tests in `tests/models/test_deepseek_v41_pipeline.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #62534 - [Doc] Document DeepSeek-V4.1-Flash Dynamo sidecar serving / 记录 DeepSeek-V4.1-Flash Dynamo sidecar 部署

- Link: https://github.com/vllm-project/vllm/pull/62534
- Status/date: merged / 2026-10-19
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; associated commits `3ff10ddeb0b7`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +69/-4, 108 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +69/-4 (73 lines); hunks: -5,7 +5,7 @@ meta:; -362,7 +362,7 @@ strategy_overrides:.
- Code diff details:
  - `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +69/-4 (73 lines); hunks: -5,7 +5,7 @@ meta:; -362,7 +362,7 @@ strategy_overrides:
- Key code excerpts:

```diff
diff -- recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml
@@ -5,7 +5,7 @@ meta:
-  date_updated: 2026-10-17
+  date_updated: 2026-10-19
@@ -362,7 +362,7 @@ strategy_overrides:
-      # about 20M tokens, measured on the InferenceX AgentX sweep. Without the
+      # about 20M tokens, measured on the InferenceX validation sweep. Without the
@@ -763,7 +763,7 @@ guide: |
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +69/-4
- Risk and verification: The matched documentation or recipe is in `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #62561 - [Doc] Document DeepSeek-V4.1-Flash B300 and GB300 Dynamo disaggregated profiles

- Link: https://github.com/vllm-project/vllm/pull/62561
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; associated commits `2296c12e47be`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +81/-4, 106 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +81/-4 (85 lines); hunks: -893,7 +893,7 @@ guide: |; -906,6 +906,84 @@ guide: |.
- Code diff details:
  - `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +81/-4 (85 lines); hunks: -893,7 +893,7 @@ guide: |; -906,6 +906,84 @@ guide: |
- Key code excerpts:

```diff
diff -- recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml
@@ -893,7 +893,7 @@ guide: |
-  ## B200 scheduling and KV offload
+  ## AgentX tuning on NVIDIA GPUs
@@ -906,6 +906,84 @@ guide: |
+  ### Dynamo disaggregated serving on B300 and GB300
+  The AgentX lanes in
+  [InferenceX #4231](https://github.com/SemiAnalysisAI/InferenceX/pull/4231) (B300) and
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +81/-4
- Risk and verification: The matched documentation or recipe is in `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #60731 - [ROCm][Perf][DSv4.1] Mono decode on MI300X and MI325X (gfx942)

- Link: https://github.com/vllm-project/vllm/pull/60731
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `tests/kernels/models/amd/test_dsv41_gfx942_cand_logits.py`, `tests/kernels/models/amd/test_dsv41_gfx942_decode_meta.py`, `tests/kernels/models/amd/test_dsv41_gfx942_draft_lm_head.py`, `tests/kernels/models/amd/test_dsv41_gfx942_fused_markov.py`, `tests/kernels/models/amd/test_dsv41_gfx942_sparse_indexer.py` and 40 files; associated commits `1a74cc7bb24e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 45 files, +8040/-164, 9391 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/ops/topk512_gfx942.cu` added +1517/-0 (1517 lines); hunks: -0,0 +1,1517; symbols: to, touching `to`; `tests/kernels/models/amd/test_dsv41_mono_gfx942.py` added +626/-0 (626 lines); hunks: -0,0 +1,626; symbols: _on_gfx942, _ld, _st, _rel_err, touching `_on_gfx942, _ld, _st`; `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +552/-41 (593 lines); hunks: -49,6 +49,13; -66,6 +73,7; symbols: put_mxfp8_group, ug_tile_task, stage_ug_tile, ug_pass, touching `put_mxfp8_group, ug_tile_task, stage_ug_tile`; `tests/models/test_dsv41_mono_decode.py` modified +367/-17 (384 lines); hunks: -1,10 +1,11; -31,8 +32,8 @@ def forward(self, *args, **kwargs):; symbols: forward, first_pre_mix, ffn, _run, touching `forward, first_pre_mix, ffn`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/ops/topk512_gfx942.cu` added +1517/-0 (1517 lines); hunks: -0,0 +1,1517; symbols: to
  - `tests/kernels/models/amd/test_dsv41_mono_gfx942.py` added +626/-0 (626 lines); hunks: -0,0 +1,626; symbols: _on_gfx942, _ld, _st, _rel_err
  - `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +552/-41 (593 lines); hunks: -49,6 +49,13; -66,6 +73,7; symbols: put_mxfp8_group, ug_tile_task, stage_ug_tile, ug_pass
  - `tests/models/test_dsv41_mono_decode.py` modified +367/-17 (384 lines); hunks: -1,10 +1,11; -31,8 +32,8 @@ def forward(self, *args, **kwargs):; symbols: forward, first_pre_mix, ffn, _run
  - `vllm/models/deepseek_v41/amd/ops/sparse_indexer.py` added +379/-0 (379 lines); hunks: -0,0 +1,379; symbols: Gfx942SparseAttnIndexer, forward_hip, gfx942_sparse_attn_indexer, _decode_step
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/ops/topk512_gfx942.cu
@@ -0,0 +1,1517 @@
+// SPDX-License-Identifier: Apache-2.0
+// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+//
+// The sparse indexer's decode top-512 for gfx942 (MI300X and MI325X).
+//
+// The helpers, processHistogramStep and topKPerRowJob in namespace vllm are
diff -- tests/kernels/models/amd/test_dsv41_mono_gfx942.py
@@ -0,0 +1,626 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""The gfx942 parts of the DeepSeek-V4.1 mono decode kernels
+(vllm/models/deepseek_v41/amd/mono) on the GPU.
+  key lists  keylist.launch, which writes K2's key lists on an index layer,
+             against a reference built in torch from its documented format.
diff -- vllm/models/deepseek_v41/amd/mono/stages/moe.py
@@ -49,6 +49,13 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/ops/topk512_gfx942.cu` added +1517/-0; `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +552/-41; `vllm/models/deepseek_v41/amd/ops/sparse_indexer.py` added +379/-0; `vllm/models/deepseek_v41/amd/ops/fused_markov.py` added +340/-0; `vllm/models/deepseek_v41/amd/ops/topk.py` added +299/-0
  - tests: `tests/kernels/models/amd/test_dsv41_mono_gfx942.py` added +626/-0; `tests/models/test_dsv41_mono_decode.py` modified +367/-17; `tests/kernels/models/amd/test_dsv41_gfx942_topk.py` added +358/-0
- Risk and verification: The selected diff files include tests in `tests/kernels/models/amd/test_dsv41_mono_gfx942.py`, `tests/models/test_dsv41_mono_decode.py`, `tests/kernels/models/amd/test_dsv41_gfx942_topk.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #62421 - [ROCm][Model] DeepSeek-V4.1 VL: stream language-model weights on ROCm

- Link: https://github.com/vllm-project/vllm/pull/62421
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/amd/vl_model.py`; associated commits `428cd0cb4a42`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +10/-10, 64 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/vl_model.py` modified +4/-6 (10 lines); hunks: -41,6 +41,7; -335,12 +336,9 @@ def get_mtp_target_hidden_states(self) -> torch.Tensor | None:; symbols: get_mtp_target_hidden_states, load_weights, touching `get_mtp_target_hidden_states, load_weights`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/vl_model.py` modified +4/-6 (10 lines); hunks: -41,6 +41,7; -335,12 +336,9 @@ def get_mtp_target_hidden_states(self) -> torch.Tensor | None:; symbols: get_mtp_target_hidden_states, load_weights
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/vl_model.py
@@ -41,6 +41,7 @@
+from vllm.models.deepseek_v4.common.vl_model import stream_language_model_first
@@ -335,12 +336,9 @@ def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
-        # Map HF names into this wrapper's namespace up front and sort, so
-        # the "language_model." group reaches the child loader as one
-        # contiguous block (AutoWeightsLoader delegates per contiguous group,
-        # and the child's load_weights finalizes fused expert weights, which
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/vl_model.py` modified +4/-6
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/amd/vl_model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #62670 - [Doc] Document DeepSeek-V4.1-Flash B300 aggregate AgentX config

- Link: https://github.com/vllm-project/vllm/pull/62670
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; associated commits `39568e2ec76a`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +33/-0, 40 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +33/-0 (33 lines); hunks: -906,6 +906,39 @@ guide: |.
- Code diff details:
  - `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +33/-0 (33 lines); hunks: -906,6 +906,39 @@ guide: |
- Key code excerpts:

```diff
diff -- recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml
@@ -906,6 +906,39 @@ guide: |
+  ### Aggregate serving on B300
+  The B300 aggregate lanes in
+  [InferenceX #4332](https://github.com/SemiAnalysisAI/InferenceX/pull/4332)
+  ([full config](https://github.com/SemiAnalysisAI/InferenceX/blob/ad96b211c783aece9914b332bff96842b2d9ae43/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/vllm
+  serve the original
+  [DeepSeek-V4.1-Flash checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +33/-0
- Risk and verification: The matched documentation or recipe is in `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #62541 - [Doc] Document the DeepSeek-V4.1-Flash B200 AgentX profile in the guide and command builder

- Link: https://github.com/vllm-project/vllm/pull/62541
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; associated commits `6083fdeaa26c`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +81/-14, 142 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +81/-14 (95 lines); hunks: -316,10 +316,16 @@ strategy_overrides:; -330,6 +336,8 @@ strategy_overrides:.
- Code diff details:
  - `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +81/-14 (95 lines); hunks: -316,10 +316,16 @@ strategy_overrides:; -330,6 +336,8 @@ strategy_overrides:
- Key code excerpts:

```diff
diff -- recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml
@@ -316,10 +316,16 @@ strategy_overrides:
-      # B200 TP2 serves the low-concurrency (c1) agentic setting: THP-backed
-      # Engram tables, 4096 batched tokens, and graphs captured up to 4092 tokens.
+      # B200 TP2 serves the low-concurrency (c1) agentic setting
+      # (SemiAnalysisAI/InferenceX#3837): THP-backed Engram tables, FlashInfer
+      # autotuning, 0.97 GPU memory, the V2 model runner, 4096 batched tokens,
+      # and graphs captured up to 4092 tokens.
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +81/-14
- Risk and verification: The matched documentation or recipe is in `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #62652 - [Bugfix][Model] Preserve target-token scoring rows during DeepSeek-V4.1 replay

- Link: https://github.com/vllm-project/vllm/pull/62652
- Status/date: merged / 2026-10-21
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v41_replay_batch.py`, `vllm/models/deepseek_v41/nvidia/model_state.py`; associated commits `85752a43c3ce`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +71/-10, 109 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_deepseek_v41_replay_batch.py` modified +66/-9 (75 lines); hunks: -21,6 +21,7; -215,14 +216,70 @@ def test_replay_batch_keeps_device_decode_boundaries(state):; symbols: test_replay_batch_keeps_device_decode_boundaries, test_prompt_logprobs_requests_keep_their_rows, test_aux_output_requests_keep_every_routing_row, touching `test_replay_batch_keeps_device_decode_boundaries, test_prompt_logprobs_requests_keep_their_rows, test_aux_output_requests_keep_every_routing_row`; `vllm/models/deepseek_v41/nvidia/model_state.py` modified +5/-1 (6 lines); hunks: -278,7 +278,11 @@ def add_request(self, req_index: int, new_req_data: NewRequ...; symbols: add_request, prepare_inputs, touching `add_request, prepare_inputs`.
- Code diff details:
  - `tests/models/test_deepseek_v41_replay_batch.py` modified +66/-9 (75 lines); hunks: -21,6 +21,7; -215,14 +216,70 @@ def test_replay_batch_keeps_device_decode_boundaries(state):; symbols: test_replay_batch_keeps_device_decode_boundaries, test_prompt_logprobs_requests_keep_their_rows, test_aux_output_requests_keep_every_routing_row
  - `vllm/models/deepseek_v41/nvidia/model_state.py` modified +5/-1 (6 lines); hunks: -278,7 +278,11 @@ def add_request(self, req_index: int, new_req_data: NewRequ...; symbols: add_request, prepare_inputs
- Key code excerpts:

```diff
diff -- tests/models/test_deepseek_v41_replay_batch.py
@@ -21,6 +21,7 @@
+from vllm.sampling_params import SamplingParams
@@ -215,14 +216,70 @@ def test_replay_batch_keeps_device_decode_boundaries(state):
-    """Every prompt row of a prompt-logprobs request is read, so it never
-    trims; the other prefills still do."""
-    state._keeps_rows_np[1] = True
-    batch = _input_batch([1, 300, 300], [500, 300, 300], PREFILLING)
diff -- vllm/models/deepseek_v41/nvidia/model_state.py
@@ -278,7 +278,11 @@ def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
-                params is not None and params.prompt_logprobs is not None
+                params is not None
+                and (
+                    params.prompt_logprobs is not None
+                    or params.prompt_logprob_token_ids is not None
+                )
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_deepseek_v41_replay_batch.py` modified +66/-9
  - runtime: `vllm/models/deepseek_v41/nvidia/model_state.py` modified +5/-1
- Risk and verification: The selected diff files include tests in `tests/models/test_deepseek_v41_replay_batch.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #62954 - [Doc] DeepSeek-V4.1-Flash: document B200 AgentX router and drop removed c64 points

- Link: https://github.com/vllm-project/vllm/pull/62954
- Status/date: merged / 2026-10-21
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; associated commits `aa4ec2093fe9`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +20/-7, 61 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +20/-7 (27 lines); hunks: -5,7 +5,7 @@ meta:; -926,14 +926,14 @@ guide: |.
- Code diff details:
  - `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +20/-7 (27 lines); hunks: -5,7 +5,7 @@ meta:; -926,14 +926,14 @@ guide: |
- Key code excerpts:

```diff
diff -- recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml
@@ -5,7 +5,7 @@ meta:
-  date_updated: 2026-10-19
+  date_updated: 2026-10-21
@@ -926,14 +926,14 @@ guide: |
-  **TP4** serves concurrency 1 to 128 with `--tensor-parallel-size 4`, THP-backed Engram tables
+  **TP4** serves concurrency 1, 4, 8, 16, 32 and 128 with `--tensor-parallel-size 4`, THP-backed Engram tables
-  | 32, 64, 128 | 64, 128, 256 | 8192 | 8190 |
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +20/-7
- Risk and verification: The matched documentation or recipe is in `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #61868 - [Perf][DSv4.1] DeepSeek-V4.1-Flash specialized decode on GB300

- Link: https://github.com/vllm-project/vllm/pull/61868
- Status/date: merged / 2026-10-21
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/deepseek_v41/__init__.py`, `tests/models/deepseek_v41/nvidia/__init__.py`, `tests/models/deepseek_v41/nvidia/specialized_decode/__init__.py`, `tests/models/deepseek_v41/nvidia/specialized_decode/test_kernels.py`, `tests/models/deepseek_v41/nvidia/specialized_decode/test_layers.py` and 41 files; associated commits `d0787e48394b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 42 files, +9996/-137, 10508 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_gemm_cute.py` added +1284/-0 (1284 lines); hunks: -0,0 +1,1284; symbols: tile_scale_bytes, RoutedExpertGemm, __init__, _setup_attributes, touching `tile_scale_bytes, RoutedExpertGemm, __init__`; `tests/models/deepseek_v41/nvidia/specialized_decode/test_kernels.py` added +1137/-0 (1137 lines); hunks: -0,0 +1,1137; symbols: _capture, _bf16_ulps, ordered, _routing, touching `_capture, _bf16_ulps, ordered`; `tests/models/deepseek_v41/nvidia/specialized_decode/test_numerics.py` added +829/-0 (829 lines); hunks: -0,0 +1,829; symbols: _late, _randn, _mix, _partial, touching `_late, _randn, _mix`; `vllm/models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_front_cute.py` added +675/-0 (675 lines); hunks: -0,0 +1,675; symbols: _asm, _f32, _u32, score_and_key, touching `_asm, _f32, _u32`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_gemm_cute.py` added +1284/-0 (1284 lines); hunks: -0,0 +1,1284; symbols: tile_scale_bytes, RoutedExpertGemm, __init__, _setup_attributes
  - `tests/models/deepseek_v41/nvidia/specialized_decode/test_kernels.py` added +1137/-0 (1137 lines); hunks: -0,0 +1,1137; symbols: _capture, _bf16_ulps, ordered, _routing
  - `tests/models/deepseek_v41/nvidia/specialized_decode/test_numerics.py` added +829/-0 (829 lines); hunks: -0,0 +1,829; symbols: _late, _randn, _mix, _partial
  - `vllm/models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_front_cute.py` added +675/-0 (675 lines); hunks: -0,0 +1,675; symbols: _asm, _f32, _u32, score_and_key
  - `vllm/models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_gemm.py` added +615/-0 (615 lines); hunks: -0,0 +1,615; symbols: max_ctas, cta_words, route_words, FrontConfig
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_gemm_cute.py
@@ -0,0 +1,1284 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# RoutedExpertGemm is modified from LowLatencyBlockscaledGemmKernel in
+# FlashInfer (flashinfer/gemm/kernels/cute_dsl/low_latency_blockscaled_gemm.py,
+# flashinfer-python 0.7.1), which carries the notice below: its operand and
+# scale-factor layouts, TMA partitioning, load warps, MMA warp and accumulator
diff -- tests/models/deepseek_v41/nvidia/specialized_decode/test_kernels.py
@@ -0,0 +1,1137 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Single-GPU kernels of the DeepSeek-V4.1 specialized decode
+(``vllm/models/deepseek_v41/nvidia/specialized_decode``), each against the stock path
+it replaces, eagerly and replayed from a CUDA graph where the decode captures
+it. Needs one SM100-family GPU; about 5 minutes, mostly kernel compilation.
diff -- tests/models/deepseek_v41/nvidia/specialized_decode/test_numerics.py
@@ -0,0 +1,829 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_gemm_cute.py` added +1284/-0; `vllm/models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_front_cute.py` added +675/-0; `vllm/models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_gemm.py` added +615/-0; `vllm/models/deepseek_v41/nvidia/specialized_decode/boundary/publishing_gemm.py` added +601/-0; `vllm/models/deepseek_v41/nvidia/ops/cute_dsl/all_reduce_mhc.py` modified +331/-122
  - tests: `tests/models/deepseek_v41/nvidia/specialized_decode/test_kernels.py` added +1137/-0; `tests/models/deepseek_v41/nvidia/specialized_decode/test_numerics.py` added +829/-0; `tests/models/deepseek_v41/nvidia/specialized_decode/test_layers.py` added +556/-0
- Risk and verification: The selected diff files include tests in `tests/models/deepseek_v41/nvidia/specialized_decode/test_kernels.py`, `tests/models/deepseek_v41/nvidia/specialized_decode/test_numerics.py`, `tests/models/deepseek_v41/nvidia/specialized_decode/test_layers.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #62971 - [Doc] DeepSeek-V4.1-Flash: fix TP4 c32 max-num-seqs in the B200 AgentX guide

- Link: https://github.com/vllm-project/vllm/pull/62971
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; associated commits `4643f4185314`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +1/-1, 9 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +1/-1 (2 lines); hunks: -933,7 +933,7 @@ guide: |.
- Code diff details:
  - `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +1/-1 (2 lines); hunks: -933,7 +933,7 @@ guide: |
- Key code excerpts:

```diff
diff -- recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml
@@ -933,7 +933,7 @@ guide: |
-  | 32, 128 | 64, 256 | 8192 | 8190 |
+  | 32, 128 | 128, 256 | 8192 | 8190 |
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +1/-1
- Risk and verification: The matched documentation or recipe is in `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #61615 - [Perf] Enable small-head FlashMLA sparse prefill for DS V4.1 on SM90

- Link: https://github.com/vllm-project/vllm/pull/61615
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/nvidia/flashmla.py`; associated commits `b579949edf93`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +14/-4, 48 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/flashmla.py` modified +13/-3 (16 lines); hunks: -22,6 +22,7; -63,6 +64,15 @@ def __init__(self, *args, **kwargs) -> None:; symbols: __init__, _get_prefill_num_heads, _o_proj, _forward_prefill, touching `__init__, _get_prefill_num_heads, _o_proj`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/flashmla.py` modified +13/-3 (16 lines); hunks: -22,6 +22,7; -63,6 +64,15 @@ def __init__(self, *args, **kwargs) -> None:; symbols: __init__, _get_prefill_num_heads, _o_proj, _forward_prefill
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/flashmla.py
@@ -22,6 +22,7 @@
+from vllm.platforms import current_platform
@@ -63,6 +64,15 @@ def __init__(self, *args, **kwargs) -> None:
+        self._prefill_num_heads = self._get_prefill_num_heads()
+    def _get_prefill_num_heads(self) -> int:
+        return (
+            self.n_local_heads
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/flashmla.py` modified +13/-3
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/nvidia/flashmla.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #63009 - [ROCm][DSv4.1] Allocate offloaded Engram tables at their exact size

- Link: https://github.com/vllm-project/vllm/pull/63009
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/common/engram.py`; associated commits `f01a76f9503c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +12/-6, 52 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/common/engram.py` modified +2/-1 (3 lines); hunks: -1053,7 +1053,8 @@ def _allocate_weights(self) -> tuple[torch.Tensor, torch.T...; symbols: _allocate_weights, touching `_allocate_weights`; `tests/kernels/test_engram.py` modified +8/-4 (12 lines); hunks: -755,9 +755,12 @@ def test_engram_lookup_matches_torch(cpu_offload, backgroun...; -768,13 +771,14 @@ def test_engram_use_thp_lookup_and_fallback(monkeypatch, r...; symbols: test_engram_lookup_matches_torch, test_engram_use_thp_lookup_and_fallback, touching `test_engram_lookup_matches_torch, test_engram_use_thp_lookup_and_fallback`; `vllm/config/engram.py` modified +2/-1 (3 lines); hunks: -52,7 +52,8 @@ class EngramConfig:; symbols: EngramConfig, _validate_shared_memory, touching `EngramConfig, _validate_shared_memory`.
- Code diff details:
  - `vllm/models/deepseek_v41/common/engram.py` modified +2/-1 (3 lines); hunks: -1053,7 +1053,8 @@ def _allocate_weights(self) -> tuple[torch.Tensor, torch.T...; symbols: _allocate_weights
  - `tests/kernels/test_engram.py` modified +8/-4 (12 lines); hunks: -755,9 +755,12 @@ def test_engram_lookup_matches_torch(cpu_offload, backgroun...; -768,13 +771,14 @@ def test_engram_use_thp_lookup_and_fallback(monkeypatch, r...; symbols: test_engram_lookup_matches_torch, test_engram_use_thp_lookup_and_fallback
  - `vllm/config/engram.py` modified +2/-1 (3 lines); hunks: -52,7 +52,8 @@ class EngramConfig:; symbols: EngramConfig, _validate_shared_memory
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/common/engram.py
@@ -1053,7 +1053,8 @@ def _allocate_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
-        if self.use_thp:
+        # pin_memory rounds up to a power of two. ROCm pins huge pages either way.
+        if self.use_thp or current_platform.is_rocm():
diff -- tests/kernels/test_engram.py
@@ -755,9 +755,12 @@ def test_engram_lookup_matches_torch(cpu_offload, background, packed, num_tokens
-@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
+@pytest.mark.skipif(
+    not current_platform.is_cuda_alike(), reason="CUDA or ROCm required"
+)
+@pytest.mark.parametrize("use_thp", [False, True])
-def test_engram_use_thp_lookup_and_fallback(monkeypatch, register_fails):
diff -- vllm/config/engram.py
@@ -52,7 +52,8 @@ class EngramConfig:
-    startup takes longer. Requires cpu_offload without dp_shared_memory."""
+    startup takes longer. Requires cpu_offload without dp_shared_memory.
+    Always on for private tables on ROCm."""
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/common/engram.py` modified +2/-1; `vllm/config/engram.py` modified +2/-1
  - tests: `tests/kernels/test_engram.py` modified +8/-4
- Risk and verification: The selected diff files include tests in `tests/kernels/test_engram.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #63007 - [Bugfix][ROCm][DSv4.1] Gather Engram hashes across DP replicas in the AMD model

- Link: https://github.com/vllm-project/vllm/pull/63007
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/amd/model.py`; associated commits `6d1909a1f23e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +40/-6, 112 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/model.py` modified +26/-2 (28 lines); hunks: -11,6 +11,7; -67,7 +68,13; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/model.py` modified +26/-2 (28 lines); hunks: -11,6 +11,7; -67,7 +68,13; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/model.py
@@ -11,6 +11,7 @@
+    get_engram_dp_size,
@@ -67,7 +68,13 @@
-from ..common.engram import Engram, EngramLayout, NgramHashState
+from ..common.engram import (
+    Engram,
+    EngramLayout,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/model.py` modified +26/-2
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/amd/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #60613 - [Bugfix][DSv4.1] Seed the -1 sentinel in the prefill sparse index workspace

- Link: https://github.com/vllm-project/vllm/pull/60613
- Status/date: merged / 2026-10-23
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/common/ops/cache_utils.py`; associated commits `9bd5c2a0582d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-0, 8 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +1/-0 (1 lines); hunks: -946,6 +946,7 @@ def combine_topk_swa_indices(; symbols: combine_topk_swa_indices, touching `combine_topk_swa_indices`.
- Code diff details:
  - `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +1/-0 (1 lines); hunks: -946,6 +946,7 @@ def combine_topk_swa_indices(; symbols: combine_topk_swa_indices
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/common/ops/cache_utils.py
@@ -946,6 +946,7 @@ def combine_topk_swa_indices(
+        combined_indices.fill_(-1)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/common/ops/cache_utils.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #63344 - [Doc][ROCm] Document DeepSeek-V4.1-Flash MI355X AgentX TP2 profiles

- Link: https://github.com/vllm-project/vllm/pull/63344
- Status/date: merged / 2026-10-23
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; associated commits `74ba6384c2f0`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +29/-1, 44 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +29/-1 (30 lines); hunks: -5,7 +5,7 @@ meta:; -824,6 +824,34 @@ guide: |.
- Code diff details:
  - `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +29/-1 (30 lines); hunks: -5,7 +5,7 @@ meta:; -824,6 +824,34 @@ guide: |
- Key code excerpts:

```diff
diff -- recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml
@@ -5,7 +5,7 @@ meta:
-  date_updated: 2026-10-21
+  date_updated: 2026-10-23
@@ -824,6 +824,34 @@ guide: |
+  ### AgentX TP2 scheduling
+  For MI355X **TP2** with AgentX-like traffic, we recommend the scheduler settings
+  from [InferenceX #4409](https://github.com/SemiAnalysisAI/InferenceX/pull/4409), using
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +29/-1
- Risk and verification: The matched documentation or recipe is in `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #62384 - [Feature][PCP] Support decoder-side SWA bounded replay with APC for DeepSeek-V4.1-Flash

- Link: https://github.com/vllm-project/vllm/pull/62384
- Status/date: merged / 2026-10-23
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v41_amd_replay_forward.py`, `tests/models/test_deepseek_v41_pcp.py`, `tests/models/test_deepseek_v41_replay_batch.py`, `vllm/models/deepseek_v41/attention.py`, `vllm/models/deepseek_v41/decoder_replay_layers.py` and 8 files; associated commits `c7476c7a6fc8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +351/-57, 693 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/model_state.py` modified +87/-25 (112 lines); hunks: -224,9 +224,15 @@ def __init__(; -235,14 +241,14 @@ def __init__(; symbols: __init__, prepare_attn, _prepare_replay_batch, touching `__init__, prepare_attn, _prepare_replay_batch`; `tests/models/test_deepseek_v41_pcp.py` modified +110/-0 (110 lines); hunks: -6,9 +6,68; -64,3 +123,54 @@ def test_pcp_gathers_routing_ids_once_after_local_input_prep...; symbols: test_replay_kv_publishes_all_pcp_owners, test_pcp_gathers_routing_ids_once_after_local_input_preparation, test_pcp_replay_pads_inputs_and_scatters_only_real_rows, run_layers, touching `test_replay_kv_publishes_all_pcp_owners, test_pcp_gathers_routing_ids_once_after_local_input_preparation, test_pcp_replay_pads_inputs_and_scatters_only_real_rows`; `tests/models/test_deepseek_v41_replay_batch.py` modified +63/-2 (65 lines); hunks: -25,6 +25,7; -58,7 +59,7; symbols: state, _input_batch, test_prompt_logprobs_requests_keep_their_rows, touching `state, _input_batch, test_prompt_logprobs_requests_keep_their_rows`; `vllm/models/deepseek_v41/attention.py` modified +21/-9 (30 lines); hunks: -548,10 +548,7 @@ def __init__(; -707,15 +704,26 @@ def forward_kv(self, positions: torch.Tensor, hidden_state...; symbols: __init__, forward_kv, bind_gemm_rs, touching `__init__, forward_kv, bind_gemm_rs`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/model_state.py` modified +87/-25 (112 lines); hunks: -224,9 +224,15 @@ def __init__(; -235,14 +241,14 @@ def __init__(; symbols: __init__, prepare_attn, _prepare_replay_batch
  - `tests/models/test_deepseek_v41_pcp.py` modified +110/-0 (110 lines); hunks: -6,9 +6,68; -64,3 +123,54 @@ def test_pcp_gathers_routing_ids_once_after_local_input_prep...; symbols: test_replay_kv_publishes_all_pcp_owners, test_pcp_gathers_routing_ids_once_after_local_input_preparation, test_pcp_replay_pads_inputs_and_scatters_only_real_rows, run_layers
  - `tests/models/test_deepseek_v41_replay_batch.py` modified +63/-2 (65 lines); hunks: -25,6 +25,7; -58,7 +59,7; symbols: state, _input_batch, test_prompt_logprobs_requests_keep_their_rows
  - `vllm/models/deepseek_v41/attention.py` modified +21/-9 (30 lines); hunks: -548,10 +548,7 @@ def __init__(; -707,15 +704,26 @@ def forward_kv(self, positions: torch.Tensor, hidden_state...; symbols: __init__, forward_kv, bind_gemm_rs
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +14/-7 (21 lines); hunks: -1059,6 +1059,7 @@ def forward(; -1095,7 +1096,9 @@ def forward(; symbols: forward, _run_replay_layers, _decoder_replay_supported
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/model_state.py
@@ -224,9 +224,15 @@ def __init__(
+            if self.pcp_size > 1:
+                assert self.decoder_replay_layers.window >= 2 * self.pcp_size, (
+                    "PCP replay requires window >= 2 * PCP size so each trimmed "
+                    "request is represented on every rank."
+                )
+                self._pcp_replay_start = UvaBufferPool(max_local_reqs, torch.int32)
diff -- tests/models/test_deepseek_v41_pcp.py
@@ -6,9 +6,68 @@
+from vllm.forward_context import ForwardContext, override_forward_context
+from vllm.models.deepseek_v41 import attention as attention_module
+from vllm.models.deepseek_v41.decoder_replay_layers import (
+    DecoderReplayLayers,
+    ReplayBatch,
+)
diff -- tests/models/test_deepseek_v41_replay_batch.py
@@ -25,6 +25,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/model_state.py` modified +87/-25; `vllm/models/deepseek_v41/attention.py` modified +21/-9; `vllm/models/deepseek_v41/nvidia/model.py` modified +14/-7; `vllm/models/deepseek_v41/decoder_replay_layers.py` modified +16/-4; `vllm/models/deepseek_v41/nvidia/flashmla.py` modified +3/-4
  - tests: `tests/models/test_deepseek_v41_pcp.py` modified +110/-0; `tests/models/test_deepseek_v41_replay_batch.py` modified +63/-2; `tests/models/test_deepseek_v41_amd_replay_forward.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/models/test_deepseek_v41_pcp.py`, `tests/models/test_deepseek_v41_replay_batch.py`, `tests/models/test_deepseek_v41_amd_replay_forward.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #62713 - [DeepSeek][ROCm] V4.1-Flash: enable --monokernel on MI325X

- Link: https://github.com/vllm-project/vllm/pull/62713
- Status/date: merged / 2026-10-24
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; associated commits `7822663cb480`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +32/-9, 83 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +32/-9 (41 lines); hunks: -42,9 +42,10 @@ model:; -147,8 +148,12 @@ variants:.
- Code diff details:
  - `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +32/-9 (41 lines); hunks: -42,9 +42,10 @@ model:; -147,8 +148,12 @@ variants:
- Key code excerpts:

```diff
diff -- recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml
@@ -42,9 +42,10 @@ model:
-    # #61082), paged MXFP4 indexer (#58671) and Gluon sparse MLA (#53492) are on
-    # main but not in 0.31.0, so AMD stays on the nightly image the AMD rows were
-    # verified on; the MI355X pip tab is hidden in the variants below.
+    # #61082), paged MXFP4 indexer (#58671) and Gluon sparse MLA (#53492), and
+    # MI325X's gfx942 monokernel (#60731), are on main but not in 0.31.0, so AMD
+    # stays on the nightly image the AMD rows were verified on; the MI325X and
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +32/-9
- Risk and verification: The matched documentation or recipe is in `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #63560 - [Recipe] DeepSeek-V4.1-Flash: AgentX lanes as tuned presets

- Link: https://github.com/vllm-project/vllm/pull/63560
- Status/date: merged / 2026-10-26
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; associated commits `bbf3d9219035`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 3 files, +701/-338, 1402 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +649/-286 (935 lines); hunks: -323,28 +323,11 @@ strategy_overrides:; -397,99 +380,644 @@ strategy_overrides:.
- Code diff details:
  - `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +649/-286 (935 lines); hunks: -323,28 +323,11 @@ strategy_overrides:; -397,99 +380,644 @@ strategy_overrides:
- Key code excerpts:

```diff
diff -- recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml
@@ -323,28 +323,11 @@ strategy_overrides:
-      # B200 TP2 serves the low-concurrency (c1) agentic setting
-      # (SemiAnalysisAI/InferenceX#3837): THP-backed Engram tables, FlashInfer
-      # autotuning, 0.97 GPU memory, the V2 model runner, 4096 batched tokens,
-      # and graphs captured up to 4092 tokens.
+      # The InferenceX AgentX settings on top are the b200_agentx_tp preset.
-          - "--kernel-config"
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +649/-286
- Risk and verification: The matched documentation or recipe is in `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #62091 - [Perf][DSv4.1] Read GPU Engram tables from peers' HBM instead of DP collectives

- Link: https://github.com/vllm-project/vllm/pull/62091
- Status/date: merged / 2026-10-26
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/common/engram.py`, `vllm/models/deepseek_v41/nvidia/model.py`; associated commits `85e199e60ca8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +164/-48, 436 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/common/engram.py` modified +77/-10 (87 lines); hunks: -60,7 +60,7; -658,6 +658,7 @@ def _engram_lookup_kernel(; symbols: _engram_lookup_kernel, __init__, touching `_engram_lookup_kernel, __init__`; `vllm/models/deepseek_v41/nvidia/model.py` modified +11/-4 (15 lines); hunks: -902,11 +902,18 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, touching `__init__`; `tests/kernels/test_engram.py` modified +3/-1 (4 lines); hunks: -574,6 +574,7 @@ def _make_embedding(cpu_offload, rows=4096, dim=256, block=32):; -627,7 +628,8 @@ def test_engram_rejects_empty_head_shards(tp_size, dp_size,...; symbols: _make_embedding, test_engram_rejects_empty_head_shards, touching `_make_embedding, test_engram_rejects_empty_head_shards`.
- Code diff details:
  - `vllm/models/deepseek_v41/common/engram.py` modified +77/-10 (87 lines); hunks: -60,7 +60,7; -658,6 +658,7 @@ def _engram_lookup_kernel(; symbols: _engram_lookup_kernel, __init__
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +11/-4 (15 lines); hunks: -902,11 +902,18 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
  - `tests/kernels/test_engram.py` modified +3/-1 (4 lines); hunks: -574,6 +574,7 @@ def _make_embedding(cpu_offload, rows=4096, dim=256, block=32):; -627,7 +628,8 @@ def test_engram_rejects_empty_head_shards(tp_size, dp_size,...; symbols: _make_embedding, test_engram_rejects_empty_head_shards
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/common/engram.py
@@ -60,7 +60,7 @@
-from vllm.distributed.parallel_state import GroupCoordinator
+from vllm.distributed.parallel_state import GroupCoordinator, in_the_same_node_as
@@ -658,6 +658,7 @@ def _engram_lookup_kernel(
+    PEER_ROWS: tl.constexpr = 0,
@@ -688,15 +689,22 @@ def _engram_lookup_kernel(
+        if PEER_ROWS:
diff -- vllm/models/deepseek_v41/nvidia/model.py
@@ -902,11 +902,18 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-            local_engram = any(
-                isinstance(layer, DeepseekV4DecoderLayer) and layer.engram is not None
-                for layer in islice(self.layers, self.start_layer, self.end_layer)
+            engram = next(
+                (
+                    layer.engram
diff -- tests/kernels/test_engram.py
@@ -574,6 +574,7 @@ def _make_embedding(cpu_offload, rows=4096, dim=256, block=32):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/common/engram.py` modified +77/-10; `vllm/models/deepseek_v41/nvidia/model.py` modified +11/-4
  - tests: `tests/kernels/test_engram.py` modified +3/-1
- Risk and verification: The selected diff files include tests in `tests/kernels/test_engram.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #63665 - [Doc][ROCm] Update DeepSeek-V4.1-Flash MI355X AgentX scheduling profiles

- Link: https://github.com/vllm-project/vllm/pull/63665
- Status/date: merged / 2026-10-26
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; associated commits `ae3bc684e021`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +58/-10, 121 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +58/-10 (68 lines); hunks: -5,7 +5,7 @@ meta:; -899,8 +899,8 @@ presets:.
- Code diff details:
  - `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +58/-10 (68 lines); hunks: -5,7 +5,7 @@ meta:; -899,8 +899,8 @@ presets:
- Key code excerpts:

```diff
diff -- recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml
@@ -5,7 +5,7 @@ meta:
-  date_updated: 2026-10-23
+  date_updated: 2026-10-25
@@ -899,8 +899,8 @@ presets:
-    description: "TP2 for concurrency 1 to 64, with 8192-token prefill chunks and a sequence cap at 16 and 32, and TP4 with resident Engram tables at 1 and 2; graphs captured to 1
-    source: { label: "InferenceX #4409", href: "https://github.com/SemiAnalysisAI/InferenceX/pull/4409", key: "dsv41flash-fp4-mi355x-vllm-agentic-dspark", revision: 7afd3b8 }
+    description: "TP2 for concurrency 1 to 64 with Engram CPU offload, and TP4 at 1 and 2 with resident Engram tables; per-point sequence caps, prefill budgets and graph sizes tun
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +58/-10
- Risk and verification: The matched documentation or recipe is in `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #63576 - [Bugfix][ROCm][DSv4.1] Await krdy before K2's combine reads klen in index-source launches

- Link: https://github.com/vllm-project/vllm/pull/63576
- Status/date: merged / 2026-10-26
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/amd/mono/attention/back.py`; associated commits `9744ada58292`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +3/-1, 11 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/mono/attention/back.py` modified +3/-1 (4 lines); hunks: -518,7 +518,9 @@ def stage_combine(c, unit):; symbols: stage_combine, touching `stage_combine`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/mono/attention/back.py` modified +3/-1 (4 lines); hunks: -518,7 +518,9 @@ def stage_combine(c, unit):; symbols: stage_combine
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/mono/attention/back.py
@@ -518,7 +518,9 @@ def stage_combine(c, unit):
-    kv_len = ld_i32(a["klen"], t)
+    if const_expr("krdy" in c):
+        await_flags(c, c["krdy"], 1, lambda u: t)
+    kv_len = ld_i32(a["klen"], t, CM_DEV if const_expr("krdy" in c) else 0)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/mono/attention/back.py` modified +3/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/amd/mono/attention/back.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #61994 - [Spec Decode] Support PCP with DSpark for DeepSeek-V4.1

- Link: https://github.com/vllm-project/vllm/pull/61994
- Status/date: merged / 2026-10-26
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v41_pcp.py`, `vllm/models/deepseek_v41/compressor.py`, `vllm/models/deepseek_v41/nvidia/model.py`; associated commits `af6665b5dd20`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +154/-32, 338 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/compressor.py` modified +35/-17 (52 lines); hunks: -61,9 +61,9 @@ class CompressorMetadata:; -113,8 +113,10 @@ def __init__(self, *args, **kwargs):; symbols: CompressorMetadata, __init__, build, _link_pcp_chunks, touching `CompressorMetadata, __init__, build`; `tests/models/test_deepseek_v41_pcp.py` modified +21/-0 (21 lines); hunks: -174,3 +174,24 @@ def test_pcp_replay_gathers_compacted_routing_ids(monkeypat...; symbols: test_pcp_replay_gathers_compacted_routing_ids, test_pcp_rejects_speculation_other_than_fixed_length_dspark, touching `test_pcp_replay_gathers_compacted_routing_ids, test_pcp_rejects_speculation_other_than_fixed_length_dspark`; `vllm/models/deepseek_v41/nvidia/model.py` modified +9/-2 (11 lines); hunks: -710,7 +710,13 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -720,7 +726,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/models/deepseek_v41/compressor.py` modified +35/-17 (52 lines); hunks: -61,9 +61,9 @@ class CompressorMetadata:; -113,8 +113,10 @@ def __init__(self, *args, **kwargs):; symbols: CompressorMetadata, __init__, build, _link_pcp_chunks
  - `tests/models/test_deepseek_v41_pcp.py` modified +21/-0 (21 lines); hunks: -174,3 +174,24 @@ def test_pcp_replay_gathers_compacted_routing_ids(monkeypat...; symbols: test_pcp_replay_gathers_compacted_routing_ids, test_pcp_rejects_speculation_other_than_fixed_length_dspark
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +9/-2 (11 lines); hunks: -710,7 +710,13 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; -720,7 +726,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/compressor.py
@@ -61,9 +61,9 @@ class CompressorMetadata:
-    # PCP only: every rank gathers the last row of each rank's local requests.
+    # PCP gathers chunk tails, including rollback rows for speculative decoding.
-    # [pcp * rows] ring slot of each request's newest row if it is open, else -1.
+    # [pcp * rows] ring slots to publish, or -1 for unused/duplicate rows.
@@ -113,8 +113,10 @@ def __init__(self, *args, **kwargs):
-        # The ring keeps only the open row under PCP, too few for spec decoding.
diff -- tests/models/test_deepseek_v41_pcp.py
@@ -174,3 +174,24 @@ def test_pcp_replay_gathers_compacted_routing_ids(monkeypatch):
+@pytest.mark.parametrize("method,adaptive", [("mtp", False), ("dspark", True)])
+def test_pcp_rejects_speculation_other_than_fixed_length_dspark(method, adaptive):
+    config = SimpleNamespace(
+        model_config=SimpleNamespace(hf_config=SimpleNamespace()),
+        quant_config=None,
+        parallel_config=SimpleNamespace(
diff -- vllm/models/deepseek_v41/nvidia/model.py
@@ -710,7 +710,13 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/compressor.py` modified +35/-17; `vllm/models/deepseek_v41/nvidia/model.py` modified +9/-2
  - tests: `tests/models/test_deepseek_v41_pcp.py` modified +21/-0
- Risk and verification: The selected diff files include tests in `tests/models/test_deepseek_v41_pcp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #59986 - [Bugfix][Attention] Keep DSV4.1 sparse prefill out of FULL cudagraphs

- Link: https://github.com/vllm-project/vllm/pull/59986
- Status/date: merged / 2026-10-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/compressor.py`, `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py`, `vllm/models/deepseek_v41/nvidia/flashmla.py`, `vllm/models/deepseek_v41/sparse_mla.py`; associated commits `8977b13a1c38`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +122/-8, 230 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` modified +25/-3 (28 lines); hunks: -31,11 +31,13; -178,15 +180,35 @@ def get_builder_cls() -> type["DeepseekV4FlashInferSparseM...; symbols: get_builder_cls, DeepseekV4FlashInferSparseMLAMetadataBuilder, get_varlen_cudagraph_max_query_len, DeepseekSparseSWAFlashInferMetadataBuilder, touching `get_builder_cls, DeepseekV4FlashInferSparseMLAMetadataBuilder, get_varlen_cudagraph_max_query_len`; `vllm/models/deepseek_v41/nvidia/flashmla.py` modified +14/-2 (16 lines); hunks: -5,6 +5,7; -24,12 +25,13; symbols: DeepseekSparseSWAFlashMLAMetadataBuilder, get_varlen_cudagraph_max_query_len, DeepseekSparseSWAFlashMLABackend, touching `DeepseekSparseSWAFlashMLAMetadataBuilder, get_varlen_cudagraph_max_query_len, DeepseekSparseSWAFlashMLABackend`; `vllm/models/deepseek_v41/sparse_mla.py` modified +13/-2 (15 lines); hunks: -19,6 +19,7; -28,7 +29,7; symbols: build, DeepseekV4FlashMLAMetadataBuilder, get_varlen_cudagraph_max_query_len, DeepseekV4FlashMLABackend, touching `build, DeepseekV4FlashMLAMetadataBuilder, get_varlen_cudagraph_max_query_len`; `vllm/models/deepseek_v41/compressor.py` modified +12/-1 (13 lines); hunks: -26,6 +26,7; -97,7 +98,17 @@ def _ring_slot_mapping_kernel(; symbols: _ring_slot_mapping_kernel, CompressorMetadataBuilder, get_varlen_cudagraph_max_query_len, __init__, touching `_ring_slot_mapping_kernel, CompressorMetadataBuilder, get_varlen_cudagraph_max_query_len`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` modified +25/-3 (28 lines); hunks: -31,11 +31,13; -178,15 +180,35 @@ def get_builder_cls() -> type["DeepseekV4FlashInferSparseM...; symbols: get_builder_cls, DeepseekV4FlashInferSparseMLAMetadataBuilder, get_varlen_cudagraph_max_query_len, DeepseekSparseSWAFlashInferMetadataBuilder
  - `vllm/models/deepseek_v41/nvidia/flashmla.py` modified +14/-2 (16 lines); hunks: -5,6 +5,7; -24,12 +25,13; symbols: DeepseekSparseSWAFlashMLAMetadataBuilder, get_varlen_cudagraph_max_query_len, DeepseekSparseSWAFlashMLABackend
  - `vllm/models/deepseek_v41/sparse_mla.py` modified +13/-2 (15 lines); hunks: -19,6 +19,7; -28,7 +29,7; symbols: build, DeepseekV4FlashMLAMetadataBuilder, get_varlen_cudagraph_max_query_len, DeepseekV4FlashMLABackend
  - `vllm/models/deepseek_v41/compressor.py` modified +12/-1 (13 lines); hunks: -26,6 +26,7; -97,7 +98,17 @@ def _ring_slot_mapping_kernel(; symbols: _ring_slot_mapping_kernel, CompressorMetadataBuilder, get_varlen_cudagraph_max_query_len, __init__
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py
@@ -31,11 +31,13 @@
+    max_decode_query_len,
+from vllm.v1.kv_cache_interface import KVCacheSpec
@@ -178,15 +180,35 @@ def get_builder_cls() -> type["DeepseekV4FlashInferSparseMLAMetadataBuilder"]:
-    """Varlen-capable metadata builder for the FlashInfer sparse MLA backend."""
+    """Varlen-decode-capable metadata builder for the FlashInfer sparse MLA backend."""
-    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.ALWAYS
diff -- vllm/models/deepseek_v41/nvidia/flashmla.py
@@ -5,6 +5,7 @@
+from vllm.config import VllmConfig
@@ -24,12 +25,13 @@
-from vllm.v1.attention.backend import AttentionCGSupport
+from vllm.v1.attention.backend import AttentionCGSupport, max_decode_query_len
+from vllm.v1.kv_cache_interface import KVCacheSpec
@@ -39,7 +41,17 @@
diff -- vllm/models/deepseek_v41/sparse_mla.py
@@ -19,6 +19,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` modified +25/-3; `vllm/models/deepseek_v41/nvidia/flashmla.py` modified +14/-2; `vllm/models/deepseek_v41/sparse_mla.py` modified +13/-2; `vllm/models/deepseek_v41/compressor.py` modified +12/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py`, `vllm/models/deepseek_v41/nvidia/flashmla.py`, `vllm/models/deepseek_v41/sparse_mla.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #63063 - [Perf][DSpark] Stack DeepSeek V41 context WKV projections

- Link: https://github.com/vllm-project/vllm/pull/63063
- Status/date: merged / 2026-10-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/nvidia/dspark.py`; associated commits `08b989da99f0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +101/-12, 218 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/dspark.py` modified +29/-6 (35 lines); hunks: -29,7 +29,10; -46,6 +49,7; symbols: __init__, precompute_and_store_context_kv, load_weights, _remap_dspark_name, touching `__init__, precompute_and_store_context_kv, load_weights`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/dspark.py` modified +29/-6 (35 lines); hunks: -29,7 +29,10; -46,6 +49,7; symbols: __init__, precompute_and_store_context_kv, load_weights, _remap_dspark_name
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/dspark.py
@@ -29,7 +29,10 @@
-from vllm.model_executor.layers.linear import ReplicatedLinear
+from vllm.model_executor.layers.linear import (
+    MergedColumnParallelLinear,
+    ReplicatedLinear,
+)
@@ -46,6 +49,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/dspark.py` modified +29/-6
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/nvidia/dspark.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #62011 - [Perf] Enable DeepGEMM sparse MQA logits on the FP8 indexer cache, DSv4.1

- Link: https://github.com/vllm-project/vllm/pull/62011
- Status/date: merged / 2026-10-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/attention.py`; associated commits `a2ad4b74b9f7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +210/-98, 590 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/attention.py` modified +11/-5 (16 lines); hunks: -1434,10 +1434,12 @@ def __init__(; -1468,9 +1470,13 @@ def __init__(; symbols: __init__, _produce_k, touching `__init__, _produce_k`; `vllm/config/attention.py` modified +9/-7 (16 lines); hunks: -97,17 +97,19 @@ class AttentionConfig:; symbols: AttentionConfig, GPU, touching `AttentionConfig, GPU`.
- Code diff details:
  - `vllm/models/deepseek_v41/attention.py` modified +11/-5 (16 lines); hunks: -1434,10 +1434,12 @@ def __init__(; -1468,9 +1470,13 @@ def __init__(; symbols: __init__, _produce_k
  - `vllm/config/attention.py` modified +9/-7 (16 lines); hunks: -97,17 +97,19 @@ class AttentionConfig:; symbols: AttentionConfig, GPU
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/attention.py
@@ -1434,10 +1434,12 @@ def __init__(
-            if not self.use_fp4_kv:
+            # DeepGEMM's sparse kernels (SM100) take either indexer cache;
+            # aiter's ROCm path is MXFP4-only.
+            if current_platform.is_rocm() and not self.use_fp4_kv:
-                    "attention_config.indexer_sparse_logits requires the MXFP4 "
-                    "indexer cache (attention_config.indexer_kv_dtype='mxfp4')."
diff -- vllm/config/attention.py
@@ -97,17 +97,19 @@ class AttentionConfig:
-    indexer_sparse_logits: bool = False
+    indexer_sparse_logits: bool | None = None
-    the whole context and masking them. Requires `indexer_kv_dtype="mxfp4"`,
-    an SM100-class GPU, DeepGEMM >= 2.8 and the DeepSelect top-k extension
-    (the top-k runs on the kernels' bf16 logits). The sparse path costs
-    O(candidate blocks) per query regardless of context length, so it pays off
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/attention.py` modified +11/-5; `vllm/config/attention.py` modified +9/-7
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/attention.py`, `vllm/config/attention.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #63155 - [Perf][DSv4.1] Capture the decoder replay graphs on the model graphs' stream

- Link: https://github.com/vllm-project/vllm/pull/63155
- Status/date: merged / 2026-10-27
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v41_decoder_replay_layers.py`, `vllm/models/deepseek_v41/amd/model.py`, `vllm/models/deepseek_v41/decoder_replay_layers.py`, `vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py`, `vllm/models/deepseek_v41/nvidia/model.py` and 7 files; associated commits `274a5e19a184`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +72/-17, 292 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py` modified +15/-3 (18 lines); hunks: -68,9 +68,21 @@ def __init__(self, vllm_config: VllmConfig, device, layers: D...; -86,7 +98,7 @@ def forward_fn(cg_mode: CUDAGraphMode) -> None:; symbols: __init__, capture_replay_graphs, create_forward_fn, forward_fn, touching `__init__, capture_replay_graphs, create_forward_fn`; `tests/models/test_deepseek_v41_decoder_replay_layers.py` modified +12/-2 (14 lines); hunks: -2,13 +2,15; -158,8 +160,16 @@ def test_replay_graph_matches_eager(monkeypatch, moe_backen...; symbols: test_replay_graph_matches_eager, fake_graph_capture, touching `test_replay_graph_matches_eager, fake_graph_capture`; `vllm/models/deepseek_v41/decoder_replay_layers.py` modified +4/-0 (4 lines); hunks: -46,6 +46,8 @@ class DecoderReplayLayers:; -55,12 +57,14 @@ def __init__(; symbols: DecoderReplayLayers, __init__, touching `DecoderReplayLayers, __init__`; `vllm/models/deepseek_v41/nvidia/model_state.py` modified +2/-1 (3 lines); hunks: -635,6 +635,7 @@ def capture_inner_cudagraphs(; -654,7 +655,7 @@ def prepare(desc: BatchExecutionDescriptor) -> None:; symbols: capture_inner_cudagraphs, prepare, _kept_input_batch, touching `capture_inner_cudagraphs, prepare, _kept_input_batch`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py` modified +15/-3 (18 lines); hunks: -68,9 +68,21 @@ def __init__(self, vllm_config: VllmConfig, device, layers: D...; -86,7 +98,7 @@ def forward_fn(cg_mode: CUDAGraphMode) -> None:; symbols: __init__, capture_replay_graphs, create_forward_fn, forward_fn
  - `tests/models/test_deepseek_v41_decoder_replay_layers.py` modified +12/-2 (14 lines); hunks: -2,13 +2,15; -158,8 +160,16 @@ def test_replay_graph_matches_eager(monkeypatch, moe_backen...; symbols: test_replay_graph_matches_eager, fake_graph_capture
  - `vllm/models/deepseek_v41/decoder_replay_layers.py` modified +4/-0 (4 lines); hunks: -46,6 +46,8 @@ class DecoderReplayLayers:; -55,12 +57,14 @@ def __init__(; symbols: DecoderReplayLayers, __init__
  - `vllm/models/deepseek_v41/nvidia/model_state.py` modified +2/-1 (3 lines); hunks: -635,6 +635,7 @@ def capture_inner_cudagraphs(; -654,7 +655,7 @@ def prepare(desc: BatchExecutionDescriptor) -> None:; symbols: capture_inner_cudagraphs, prepare, _kept_input_batch
  - `vllm/models/deepseek_v41/nvidia/specialized_decode/runtime/model_state.py` modified +2/-1 (3 lines); hunks: -154,6 +154,7 @@ def capture_inner_cudagraphs(; -173,5 +174,5 @@ def capture_inner_cudagraphs(; symbols: capture_inner_cudagraphs
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py
@@ -68,9 +68,21 @@ def __init__(self, vllm_config: VllmConfig, device, layers: DecoderReplayLayers)
-        self, prepare: Callable[[BatchExecutionDescriptor], None]
+        self,
+        prepare: Callable[[BatchExecutionDescriptor], None],
+        stream: torch.cuda.Stream | None = None,
-        """Capture each size on the replay batch ``prepare`` sets on the layers."""
+        """Capture each size on the replay batch ``prepare`` sets on the layers.
diff -- tests/models/test_deepseek_v41_decoder_replay_layers.py
@@ -2,13 +2,15 @@
+from contextlib import contextmanager
+from vllm.distributed.parallel_state import GraphCaptureContext
@@ -158,8 +160,16 @@ def test_replay_graph_matches_eager(monkeypatch, moe_backend, ids_dtype):
-    capture = torch.cuda.stream(torch.cuda.Stream())
-    monkeypatch.setattr(cudagraph_utils, "graph_capture", lambda device: capture)
+    @contextmanager
diff -- vllm/models/deepseek_v41/decoder_replay_layers.py
@@ -46,6 +46,8 @@ class DecoderReplayLayers:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py` modified +15/-3; `vllm/models/deepseek_v41/decoder_replay_layers.py` modified +4/-0; `vllm/models/deepseek_v41/nvidia/model_state.py` modified +2/-1; `vllm/models/deepseek_v41/nvidia/specialized_decode/runtime/model_state.py` modified +2/-1; `vllm/models/deepseek_v41/amd/model.py` modified +1/-0; `vllm/models/deepseek_v41/nvidia/model.py` modified +1/-0
  - tests: `tests/models/test_deepseek_v41_decoder_replay_layers.py` modified +12/-2
- Risk and verification: The selected diff files include tests in `tests/models/test_deepseek_v41_decoder_replay_layers.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #63018 - [Perf][DSv4.1] Tile the NVFP4 compressed-KV dequant-gather

- Link: https://github.com/vllm-project/vllm/pull/63018
- Status/date: merged / 2026-10-28
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/common/ops/cache_utils.py`; associated commits `6abdff59301f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +205/-27, 288 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +53/-27 (80 lines); hunks: -602,8 +602,12 @@ def _dequantize_and_gather_k_nvfp4_kernel(; -616,35 +620,52 @@ def _dequantize_and_gather_k_nvfp4_kernel(; symbols: _dequantize_and_gather_k_nvfp4_kernel, gather_num_workers, dequantize_and_gather_k_cache_triton, touching `_dequantize_and_gather_k_nvfp4_kernel, gather_num_workers, dequantize_and_gather_k_cache_triton`.
- Code diff details:
  - `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +53/-27 (80 lines); hunks: -602,8 +602,12 @@ def _dequantize_and_gather_k_nvfp4_kernel(; -616,35 +620,52 @@ def _dequantize_and_gather_k_nvfp4_kernel(; symbols: _dequantize_and_gather_k_nvfp4_kernel, gather_num_workers, dequantize_and_gather_k_cache_triton
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/common/ops/cache_utils.py
@@ -602,8 +602,12 @@ def _dequantize_and_gather_k_nvfp4_kernel(
+    TILE: tl.constexpr,  # tokens per iteration
-    """Gather and dequantize V4.1 NVFP4 rows into a bf16 workspace."""
+    """Gather and dequantize V4.1 NVFP4 rows into a bf16 workspace, TILE tokens
+    per iteration. A nibble placed as fp16 bits (sign at 15, exponent and
+    mantissa at 11:9) reads as e2m1 * 2^-14; times scale * 2^14 the fp32 product
+    is exact, so the bf16 result matches a direct decode."""
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +53/-27
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/common/ops/cache_utils.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #63914 - [Bugfix][DSv4.1] Keep the specialized decode's FlashInfer paths on newer FlashInfer

- Link: https://github.com/vllm-project/vllm/pull/63914
- Status/date: merged / 2026-10-28
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/deepseek_v41/nvidia/specialized_decode/test_kernels.py`, `tests/models/deepseek_v41/nvidia/specialized_decode/test_numerics.py`, `vllm/models/deepseek_v41/nvidia/specialized_decode/AGENTS.md`, `vllm/models/deepseek_v41/nvidia/specialized_decode/__init__.py`, `vllm/models/deepseek_v41/nvidia/specialized_decode/attention/mxfp8.py` and 6 files; associated commits `ed6b8f4cd2b4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +71/-40, 228 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/specialized_decode/attention/sparse_mla.py` modified +31/-4 (35 lines); hunks: -18,19 +18,23; -41,17 +45,40; symbols: _takes_kv_counters, kv_counter_buffer, touching `_takes_kv_counters, kv_counter_buffer`; `vllm/models/deepseek_v41/nvidia/specialized_decode/AGENTS.md` modified +14/-8 (22 lines); hunks: -36,22 +36,28 @@ collectives and would hang. Which forward steps use the exec...; `tests/models/deepseek_v41/nvidia/specialized_decode/test_numerics.py` modified +9/-11 (20 lines); hunks: -18,13 +18,12; -809,14 +808,13 @@ def run(replays: int) -> str | None:; symbols: run, test_specialized_decode_numerics, touching `run, test_specialized_decode_numerics`; `vllm/models/deepseek_v41/nvidia/specialized_decode/__init__.py` modified +11/-9 (20 lines); hunks: -16,6 +16,7; -37,10 +38,11; symbols: DecodeConfig, uses_checked_flashinfer, touching `DecodeConfig, uses_checked_flashinfer`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/specialized_decode/attention/sparse_mla.py` modified +31/-4 (35 lines); hunks: -18,19 +18,23; -41,17 +45,40; symbols: _takes_kv_counters, kv_counter_buffer
  - `vllm/models/deepseek_v41/nvidia/specialized_decode/AGENTS.md` modified +14/-8 (22 lines); hunks: -36,22 +36,28 @@ collectives and would hang. Which forward steps use the exec...
  - `tests/models/deepseek_v41/nvidia/specialized_decode/test_numerics.py` modified +9/-11 (20 lines); hunks: -18,13 +18,12; -809,14 +808,13 @@ def run(replays: int) -> str | None:; symbols: run, test_specialized_decode_numerics
  - `vllm/models/deepseek_v41/nvidia/specialized_decode/__init__.py` modified +11/-9 (20 lines); hunks: -16,6 +16,7; -37,10 +38,11; symbols: DecodeConfig, uses_checked_flashinfer
  - `vllm/models/deepseek_v41/nvidia/specialized_decode/attention/mxfp8.py` modified +5/-7 (12 lines); hunks: -33,7 +33,7; -134,12 +134,10 @@ def run_zeros(linear: nn.Module, rows: int) -> torch.Tensor:; symbols: run_zeros, pinned_tactics
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/specialized_decode/attention/sparse_mla.py
@@ -18,19 +18,23 @@
+import inspect
+from functools import cache
+from vllm.logger import init_logger
-from .. import uses_checked_flashinfer
+logger = init_logger(__name__)
@@ -41,17 +45,40 @@
diff -- vllm/models/deepseek_v41/nvidia/specialized_decode/AGENTS.md
@@ -36,22 +36,28 @@ collectives and would hang. Which forward steps use the executor depends
-Four features run only on flashinfer-python 0.7.2 (`FLASHINFER_VERSION`, the
-version `requirements/cuda.txt` pins). Three use FlashInfer internals:
+Two features use FlashInfer internals and run on flashinfer-python 0.7.2 or
+newer (`MIN_FLASHINFER_VERSION`):
-  `flashinfer.cute_dsl.fp4_common`);
-- the pinned MXFP8 GEMM tactics: the low-latency GEMM's `autotune_tactics`.
diff -- tests/models/deepseek_v41/nvidia/specialized_decode/test_numerics.py
@@ -18,13 +18,12 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/specialized_decode/attention/sparse_mla.py` modified +31/-4; `vllm/models/deepseek_v41/nvidia/specialized_decode/AGENTS.md` modified +14/-8; `vllm/models/deepseek_v41/nvidia/specialized_decode/__init__.py` modified +11/-9; `vllm/models/deepseek_v41/nvidia/specialized_decode/attention/mxfp8.py` modified +5/-7
  - tests: `tests/models/deepseek_v41/nvidia/specialized_decode/test_numerics.py` modified +9/-11; `tests/models/deepseek_v41/nvidia/specialized_decode/test_kernels.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `tests/models/deepseek_v41/nvidia/specialized_decode/test_numerics.py`, `tests/models/deepseek_v41/nvidia/specialized_decode/test_kernels.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #63047 - [Bugfix][DSv4.1] Budget prefill memory the startup profile misses

- Link: https://github.com/vllm-project/vllm/pull/63047
- Status/date: merged / 2026-10-29
- Trace source: `git log --name-only -- <model-files>` found it through `tests/v1/attention/test_indexer_deepseek_v4_slot_mapping.py`, `vllm/models/deepseek_v41/amd/model.py`, `vllm/models/deepseek_v41/nvidia/model.py`; associated commits `7ab756940a89`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +69/-34, 207 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/model.py` modified +5/-6 (11 lines); hunks: -11,7 +11,6; -706,9 +705,8 @@ def forward(; symbols: forward, touching `forward`; `vllm/models/deepseek_v41/nvidia/model.py` modified +6/-5 (11 lines); hunks: -13,7 +13,6; -583,6 +582,7 @@ def forward(; symbols: forward, touching `forward`; `tests/v1/attention/test_indexer_deepseek_v4_slot_mapping.py` modified +26/-0 (26 lines); hunks: -668,3 +668,29 @@ def test_indexer_prefill_budget_matches_compressed_workspac...; symbols: test_indexer_prefill_budget_matches_compressed_workspace, test_indexer_expanded_block_table_sized_by_decode_tokens, touching `test_indexer_prefill_budget_matches_compressed_workspace, test_indexer_expanded_block_table_sized_by_decode_tokens`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/model.py` modified +5/-6 (11 lines); hunks: -11,7 +11,6; -706,9 +705,8 @@ def forward(; symbols: forward
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +6/-5 (11 lines); hunks: -13,7 +13,6; -583,6 +582,7 @@ def forward(; symbols: forward
  - `tests/v1/attention/test_indexer_deepseek_v4_slot_mapping.py` modified +26/-0 (26 lines); hunks: -668,3 +668,29 @@ def test_indexer_prefill_budget_matches_compressed_workspac...; symbols: test_indexer_prefill_budget_matches_compressed_workspace, test_indexer_expanded_block_table_sized_by_decode_tokens
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/model.py
@@ -11,7 +11,6 @@
-    get_engram_dp_size,
@@ -706,9 +705,8 @@ def forward(
-        # and consumed by the engram layers (1 and 14) below. Skipped on
-        # profile runs (KV cache unbound -> no slot space to key the rolling
-        # compressed-id cache into).
+        # and consumed by the engram layers (1 and 14) below. Profile runs
diff -- vllm/models/deepseek_v41/nvidia/model.py
@@ -13,7 +13,6 @@
-    get_engram_dp_size,
@@ -583,6 +582,7 @@ def forward(
+            del previous_post
@@ -1000,8 +1000,8 @@ def forward(
-        # and consumed by the engram layers (1 and 14) below. Skipped on
-        # profile runs (KV cache unbound).
diff -- tests/v1/attention/test_indexer_deepseek_v4_slot_mapping.py
@@ -668,3 +668,29 @@ def test_indexer_prefill_budget_matches_compressed_workspace(compress_ratio):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/model.py` modified +5/-6; `vllm/models/deepseek_v41/nvidia/model.py` modified +6/-5
  - tests: `tests/v1/attention/test_indexer_deepseek_v4_slot_mapping.py` modified +26/-0
- Risk and verification: The selected diff files include tests in `tests/v1/attention/test_indexer_deepseek_v4_slot_mapping.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #64532 - [ROCm][DSv4.1] Lift the skinny-GEMM cap in the gfx942 draft lm_head test

- Link: https://github.com/vllm-project/vllm/pull/64532
- Status/date: merged / 2026-10-29
- Trace source: `git log --name-only -- <model-files>` found it through `tests/kernels/models/amd/test_dsv41_gfx942_draft_lm_head.py`; associated commits `de83f5584821`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +28/-3, 45 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/kernels/models/amd/test_dsv41_gfx942_draft_lm_head.py` modified +28/-3 (31 lines); hunks: -6,9 +6,11; -75,6 +77,29 @@ def counted(weight, x, *args, **kwargs):; symbols: counted, _shard_under_skinny_cap, test_draft_lm_head_takes_5_rows_off_wvsplitk, touching `counted, _shard_under_skinny_cap, test_draft_lm_head_takes_5_rows_off_wvsplitk`.
- Code diff details:
  - `tests/kernels/models/amd/test_dsv41_gfx942_draft_lm_head.py` modified +28/-3 (31 lines); hunks: -6,9 +6,11; -75,6 +77,29 @@ def counted(weight, x, *args, **kwargs):; symbols: counted, _shard_under_skinny_cap, test_draft_lm_head_takes_5_rows_off_wvsplitk
- Key code excerpts:

```diff
diff -- tests/kernels/models/amd/test_dsv41_gfx942_draft_lm_head.py
@@ -6,9 +6,11 @@
-which sends up to 5 rows to wvSplitK. The tests count the wvSplitK calls of
-vLLM's dispatch on the draft's lm_head shard at TP 4 and compare the logits
-with an fp32 GEMM.
+which sends up to 5 rows to wvSplitK. This shard is 315 MiB, over the
+memory-side cache, so the skinny-GEMM guard would skip wvSplitK for n > 1.
+The counting test lifts that cap to the shard. The guard has its own tests.
```

- Extracted files (not manually reviewed):
  - tests: `tests/kernels/models/amd/test_dsv41_gfx942_draft_lm_head.py` modified +28/-3
- Risk and verification: The selected diff files include tests in `tests/kernels/models/amd/test_dsv41_gfx942_draft_lm_head.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #59131 - [Perf][DSv4.1] Gather the compressed KV once per KV-source group in prefill

- Link: https://github.com/vllm-project/vllm/pull/59131
- Status/date: merged / 2026-10-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py`; associated commits `98fc6da9d735`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +155/-23, 261 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` modified +40/-19 (59 lines); hunks: -324,9 +324,18 @@ def _reserve_prefill_workspace(self, q: torch.Tensor) -> None:; -424,27 +433,39 @@ def _forward_prefill_mega(; symbols: _reserve_prefill_workspace, _prefill_index_workspace_specs, _forward_prefill_mega, touching `_reserve_prefill_workspace, _prefill_index_workspace_specs, _forward_prefill_mega`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` modified +40/-19 (59 lines); hunks: -324,9 +324,18 @@ def _reserve_prefill_workspace(self, q: torch.Tensor) -> None:; -424,27 +433,39 @@ def _forward_prefill_mega(; symbols: _reserve_prefill_workspace, _prefill_index_workspace_specs, _forward_prefill_mega
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py
@@ -324,9 +324,18 @@ def _reserve_prefill_workspace(self, q: torch.Tensor) -> None:
-        combined_topk = round_up(top_k + self.window_size, 128)
+        # One request covers the KV chunk (retained at the tail at runtime) and
+        # the index scratch (taken from the head) side by side.
+            *self._prefill_index_workspace_specs(top_k),
+        )
+    def _prefill_index_workspace_specs(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` modified +40/-19
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #62359 - [Perf][DSv4.1] Share Engram host tables as host-NUMA cuMem across DP ranks

- Link: https://github.com/vllm-project/vllm/pull/62359
- Status/date: merged / 2026-10-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/common/engram.py`; associated commits `4e0ad5720361`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +418/-68, 646 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/common/engram.py` modified +119/-42 (161 lines); hunks: -37,6 +37,7; -75,6 +76,7; symbols: gather_engram_hashes, describe_error, gather_errors, _shm_shortfall, touching `gather_engram_hashes, describe_error, gather_errors`; `vllm/config/engram.py` modified +5/-4 (9 lines); hunks: -44,10 +44,11 @@ class EngramConfig:; symbols: EngramConfig, touching `EngramConfig`.
- Code diff details:
  - `vllm/models/deepseek_v41/common/engram.py` modified +119/-42 (161 lines); hunks: -37,6 +37,7; -75,6 +76,7; symbols: gather_engram_hashes, describe_error, gather_errors, _shm_shortfall
  - `vllm/config/engram.py` modified +5/-4 (9 lines); hunks: -44,10 +44,11 @@ class EngramConfig:; symbols: EngramConfig
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/common/engram.py
@@ -37,6 +37,7 @@
+import platform
@@ -75,6 +76,7 @@
+from vllm.utils.cpu_resource_utils import get_available_memory
@@ -778,46 +780,132 @@ def gather_engram_hashes(
+def describe_error(exc: Exception) -> str:
+    return f"{type(exc).__name__}: {exc}"
diff -- vllm/config/engram.py
@@ -44,10 +44,11 @@ class EngramConfig:
-    memory without per-step Engram DP collectives. Requires sufficient
-    /dev/shm capacity and a shared IPC namespace. Defaults to enabled whenever
-    the other settings allow it, falling back to per-replica tables when DP
-    replicas are not co-located on one node or /dev/shm cannot hold them."""
+    memory without per-step Engram DP collectives. Uses host-NUMA cuMem shared
+    by FABRIC handle where supported, else /dev/shm (which then needs capacity
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/common/engram.py` modified +119/-42; `vllm/config/engram.py` modified +5/-4
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/common/engram.py`, `vllm/config/engram.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #63816 - [Bugfix][ROCm][DSv4.1] Guard NaN scores in gfx942 mono routing

- Link: https://github.com/vllm-project/vllm/pull/63816
- Status/date: merged / 2026-10-29
- Trace source: `git log --name-only -- <model-files>` found it through `tests/kernels/models/amd/test_dsv41_mono_gfx942.py`, `vllm/models/deepseek_v41/amd/mono/stages/moe.py`; associated commits `e18e2c70c5cd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +109/-2, 135 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/kernels/models/amd/test_dsv41_mono_gfx942.py` modified +105/-0 (105 lines); hunks: -624,3 +624,108 @@ def test_contrib_942_is_bf16_of_product(routing):; symbols: test_contrib_942_is_bf16_of_product, _build_nan_route, Lds, U, touching `test_contrib_942_is_bf16_of_product, _build_nan_route, Lds`; `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +4/-2 (6 lines); hunks: -427,13 +427,15 @@ def stage_route(c, t):; -453,7 +455,7 @@ def stage_route(c, t):; symbols: stage_route, touching `stage_route`.
- Code diff details:
  - `tests/kernels/models/amd/test_dsv41_mono_gfx942.py` modified +105/-0 (105 lines); hunks: -624,3 +624,108 @@ def test_contrib_942_is_bf16_of_product(routing):; symbols: test_contrib_942_is_bf16_of_product, _build_nan_route, Lds, U
  - `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +4/-2 (6 lines); hunks: -427,13 +427,15 @@ def stage_route(c, t):; -453,7 +455,7 @@ def stage_route(c, t):; symbols: stage_route
- Key code excerpts:

```diff
diff -- tests/kernels/models/amd/test_dsv41_mono_gfx942.py
@@ -624,3 +624,108 @@ def test_contrib_942_is_bf16_of_product(routing):
+def _build_nan_route(rs):
+    """stage_route then load_route, then a flat load of each ordered pick.
+    The draft's all-NaN scores pick one expert twice. load_route counts picks
+    with a token bitmap, so the order table is short and the unread entries stay
+    at the sentinel. The flat load of that index is the gather that faults."""
+    from vllm.models.deepseek_v41.amd.mono.common.sync import Addr, Mailbox, Space
diff -- vllm/models/deepseek_v41/amd/mono/stages/moe.py
@@ -427,13 +427,15 @@ def stage_route(c, t):
+        neg = fx.Float32(float("-inf"))
-            vals.append(fx.max(sc + ld_f32(a["bias"], e), fx.Float32(float("-inf"))))
+            val = fx.max(sc + ld_f32(a["bias"], e), neg)
+            vals.append(fx.isnan(val).select(neg, val))
@@ -453,7 +455,7 @@ def stage_route(c, t):
-            ball = ballot(cv == best)
```

- Extracted files (not manually reviewed):
  - tests: `tests/kernels/models/amd/test_dsv41_mono_gfx942.py` modified +105/-0
  - runtime: `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +4/-2
- Risk and verification: The selected diff files include tests in `tests/kernels/models/amd/test_dsv41_mono_gfx942.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #64101 - [ROCm][Perf][DSv4.1] Mono decode at TP8 on MI355X

- Link: https://github.com/vllm-project/vllm/pull/64101
- Status/date: merged / 2026-10-29
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_dsv41_mono_layers.py`, `tests/models/test_dsv41_mono_numerics.py`, `vllm/models/deepseek_v41/amd/mono/README.md`, `vllm/models/deepseek_v41/amd/mono/attention/back.py`, `vllm/models/deepseek_v41/amd/mono/attention/plan.py` and 7 files; associated commits `f97a8d664796`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +72/-23, 188 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/mono/attention/back.py` modified +20/-11 (31 lines); hunks: -370,7 +370,7 @@ def stage_split(c, unit):; -489,13 +489,22 @@ def stage_split(c, unit):; symbols: stage_split, store_part, back_lds_members, SplitLds, touching `stage_split, store_part, back_lds_members`; `vllm/models/deepseek_v41/amd/mono/stages/gemv.py` modified +12/-4 (16 lines); hunks: -96,18 +96,26 @@ def _fp8_step_load(c, r_w, r_ws, k, rg, st, row_major=False):; symbols: _fp8_step_load, touching `_fp8_step_load`; `vllm/models/deepseek_v41/amd/mono/attention/plan.py` modified +11/-2 (13 lines); hunks: -57,15 +57,24 @@ class Dims:; symbols: Dims, __post_init__, heads, head_tiles, touching `Dims, __post_init__, heads`; `tests/models/test_dsv41_mono_layers.py` modified +2/-2 (4 lines); hunks: -70,7 +70,7 @@ def _arch() -> str:; -314,7 +314,7 @@ def _rel(a: torch.Tensor, b: torch.Tensor) -> float:; symbols: _arch, _rel, test_mono_decode_matches_the_model, touching `_arch, _rel, test_mono_decode_matches_the_model`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/mono/attention/back.py` modified +20/-11 (31 lines); hunks: -370,7 +370,7 @@ def stage_split(c, unit):; -489,13 +489,22 @@ def stage_split(c, unit):; symbols: stage_split, store_part, back_lds_members, SplitLds
  - `vllm/models/deepseek_v41/amd/mono/stages/gemv.py` modified +12/-4 (16 lines); hunks: -96,18 +96,26 @@ def _fp8_step_load(c, r_w, r_ws, k, rg, st, row_major=False):; symbols: _fp8_step_load
  - `vllm/models/deepseek_v41/amd/mono/attention/plan.py` modified +11/-2 (13 lines); hunks: -57,15 +57,24 @@ class Dims:; symbols: Dims, __post_init__, heads, head_tiles
  - `tests/models/test_dsv41_mono_layers.py` modified +2/-2 (4 lines); hunks: -70,7 +70,7 @@ def _arch() -> str:; -314,7 +314,7 @@ def _rel(a: torch.Tensor, b: torch.Tensor) -> float:; symbols: _arch, _rel, test_mono_decode_matches_the_model
  - `vllm/models/deepseek_v41/amd/mono_decode.py` modified +2/-2 (4 lines); hunks: -354,8 +354,8 @@ def _create(; symbols: _create
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/mono/attention/back.py
@@ -370,7 +370,7 @@ def stage_split(c, unit):
-        lst = st + d.heads * nkt
+        lst = st + d.heads_pad * nkt
@@ -489,13 +489,22 @@ def stage_split(c, unit):
-            for hlf in range_constexpr(2):
-                bo.buffer_store(
-                    fx.Vector.from_elements(words[4 * hlf : 4 * hlf + 4], fx.Int32),
diff -- vllm/models/deepseek_v41/amd/mono/stages/gemv.py
@@ -96,18 +96,26 @@ def _fp8_step_load(c, r_w, r_ws, k, rg, st, row_major=False):
-    layout, k % 64 == 0): the same registers from a row-major [N, K] weight --
-    lane l row 16 rg + l % 16, K bytes 128 st + 16 (l // 16) .. and + 64."""
+    layout, k % 32 == 0): the same registers from a row-major [N, K] weight --
+    lane l row 16 rg + l % 16, K bytes 128 st + 16 (l // 16) .. and + 64; with
+    k % 64 == 32 (TP8's shared expert, K = 288) the last step's upper lanes are
+    clamped into the row, as in the shuffled layout."""
diff -- vllm/models/deepseek_v41/amd/mono/attention/plan.py
@@ -57,15 +57,24 @@ class Dims:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/mono/attention/back.py` modified +20/-11; `vllm/models/deepseek_v41/amd/mono/stages/gemv.py` modified +12/-4; `vllm/models/deepseek_v41/amd/mono/attention/plan.py` modified +11/-2; `vllm/models/deepseek_v41/amd/mono_decode.py` modified +2/-2; `vllm/models/deepseek_v41/amd/mono/README.md` modified +1/-1
  - tests: `tests/models/test_dsv41_mono_layers.py` modified +2/-2; `tests/models/test_dsv41_mono_numerics.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `tests/models/test_dsv41_mono_layers.py`, `tests/models/test_dsv41_mono_numerics.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #63885 - [ROCm][Perf][DSv4.1] Build the SWA decode metadata in one launch

- Link: https://github.com/vllm-project/vllm/pull/63885
- Status/date: merged / 2026-10-30
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_dsv41_mono_decode.py`, `vllm/models/deepseek_v41/amd/ops/__init__.py`, `vllm/models/deepseek_v41/amd/ops/swa_decode_meta.py`, `vllm/models/deepseek_v41/amd/rocm.py`; associated commits `e49ea84e929e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +85/-9, 163 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_dsv41_mono_decode.py` modified +59/-0 (59 lines); hunks: -8,6 +8,7; -732,6 +733,64 @@ def test_rocm_attention_takes_the_gfx942_indexer_with_the_f...; symbols: test_rocm_attention_takes_the_gfx942_indexer_with_the_flag, test_swa_decode_meta_runs_on_cdna3_and_cdna4_with_the_flag, test_dspark_speculator_asks_the_draft_model_first, touching `test_rocm_attention_takes_the_gfx942_indexer_with_the_flag, test_swa_decode_meta_runs_on_cdna3_and_cdna4_with_the_flag, test_dspark_speculator_asks_the_draft_model_first`; `vllm/models/deepseek_v41/amd/ops/__init__.py` modified +19/-3 (22 lines); hunks: -1,14 +1,16; -28,15 +30,29 @@ def record_monokernel(vllm_config) -> None:; symbols: record_monokernel, enabled, swa_decode_meta_enabled, touching `record_monokernel, enabled, swa_decode_meta_enabled`; `vllm/models/deepseek_v41/amd/ops/swa_decode_meta.py` modified +6/-5 (11 lines); hunks: -22,16 +22,17; -182,7 +183,7 @@ def build(builder, common_prefix_len, cam, fast_build, repla...; symbols: build, touching `build`; `vllm/models/deepseek_v41/amd/rocm.py` modified +1/-1 (2 lines); hunks: -380,7 +380,7 @@ def build(; symbols: build, touching `build`.
- Code diff details:
  - `tests/models/test_dsv41_mono_decode.py` modified +59/-0 (59 lines); hunks: -8,6 +8,7; -732,6 +733,64 @@ def test_rocm_attention_takes_the_gfx942_indexer_with_the_f...; symbols: test_rocm_attention_takes_the_gfx942_indexer_with_the_flag, test_swa_decode_meta_runs_on_cdna3_and_cdna4_with_the_flag, test_dspark_speculator_asks_the_draft_model_first
  - `vllm/models/deepseek_v41/amd/ops/__init__.py` modified +19/-3 (22 lines); hunks: -1,14 +1,16; -28,15 +30,29 @@ def record_monokernel(vllm_config) -> None:; symbols: record_monokernel, enabled, swa_decode_meta_enabled
  - `vllm/models/deepseek_v41/amd/ops/swa_decode_meta.py` modified +6/-5 (11 lines); hunks: -22,16 +22,17; -182,7 +183,7 @@ def build(builder, common_prefix_len, cam, fast_build, repla...; symbols: build
  - `vllm/models/deepseek_v41/amd/rocm.py` modified +1/-1 (2 lines); hunks: -380,7 +380,7 @@ def build(; symbols: build
- Key code excerpts:

```diff
diff -- tests/models/test_dsv41_mono_decode.py
@@ -8,6 +8,7 @@
+from collections import defaultdict
@@ -732,6 +733,64 @@ def test_rocm_attention_takes_the_gfx942_indexer_with_the_flag(
+@pytest.mark.parametrize("monokernel", [True, False])
+@pytest.mark.parametrize("cdna", [3, 4])
+def test_swa_decode_meta_runs_on_cdna3_and_cdna4_with_the_flag(
+    monkeypatch, cdna, monokernel
diff -- vllm/models/deepseek_v41/amd/ops/__init__.py
@@ -1,14 +1,16 @@
-"""gfx942 (MI300X, MI325X) decode helpers for DeepSeek-V4.1.
+"""gfx942 (MI300X, MI325X) decode helpers for DeepSeek-V4.1. swa_decode_meta
+also runs on gfx950 (MI355X).
-wvSplitK. All of them run only when ``enabled()`` is true.
+wvSplitK. All of them run only when ``enabled()`` is true, except
+``swa_decode_meta``, which runs when ``swa_decode_meta_enabled()`` is true.
diff -- vllm/models/deepseek_v41/amd/ops/swa_decode_meta.py
@@ -22,16 +22,17 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_dsv41_mono_decode.py` modified +59/-0
  - runtime: `vllm/models/deepseek_v41/amd/ops/__init__.py` modified +19/-3; `vllm/models/deepseek_v41/amd/ops/swa_decode_meta.py` modified +6/-5; `vllm/models/deepseek_v41/amd/rocm.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `tests/models/test_dsv41_mono_decode.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #61971 - [Perf][DSv4.1] Bump FlashMLA to pass int64 positions to MegaAttn

- Link: https://github.com/vllm-project/vllm/pull/61971
- Status/date: merged / 2026-10-30
- Trace source: `git log --name-only -- <model-files>` found it through `benchmarks/kernels/benchmark_dsv41_mega_attn.py`, `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py`; associated commits `53624fc952d1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +8/-11, 87 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` modified +6/-8 (14 lines); hunks: -293,14 +293,12 @@ def forward_mqa(; -309,7 +307,7 @@ def forward_mqa(; symbols: forward_mqa, _decode_compressed_kv_and_topk, _forward_decode_mega, touching `forward_mqa, _decode_compressed_kv_and_topk, _forward_decode_mega`; `benchmarks/kernels/benchmark_dsv41_mega_attn.py` modified +1/-2 (3 lines); hunks: -118,7 +118,6 @@ def bench_decode(s_q, device, topk_extra, extra_bytes, local...; -177,7 +176,7 @@ def mega():; symbols: bench_decode, mega, touching `bench_decode, mega`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` modified +6/-8 (14 lines); hunks: -293,14 +293,12 @@ def forward_mqa(; -309,7 +307,7 @@ def forward_mqa(; symbols: forward_mqa, _decode_compressed_kv_and_topk, _forward_decode_mega
  - `benchmarks/kernels/benchmark_dsv41_mega_attn.py` modified +1/-2 (3 lines); hunks: -118,7 +118,6 @@ def bench_decode(s_q, device, topk_extra, extra_bytes, local...; -177,7 +176,7 @@ def mega():; symbols: bench_decode, mega
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py
@@ -293,14 +293,12 @@ def forward_mqa(
-        # The kernel takes int32 RoPE positions.
-        positions_int32 = positions.to(torch.int32)
-                positions_int32[num_decode_tokens:],
+                positions[num_decode_tokens:],
@@ -309,7 +307,7 @@ def forward_mqa(
-                positions_int32[:num_decode_tokens],
diff -- benchmarks/kernels/benchmark_dsv41_mega_attn.py
@@ -118,7 +118,6 @@ def bench_decode(s_q, device, topk_extra, extra_bytes, local_heads):
-    pos32 = positions.to(torch.int32)
@@ -177,7 +176,7 @@ def mega():
-            pos32,
+            positions,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` modified +6/-8
  - other: `benchmarks/kernels/benchmark_dsv41_mega_attn.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #64094 - [ROCm][DSv4.1][Perf] Enable prefix-cache SWA replay on gfx950

- Link: https://github.com/vllm-project/vllm/pull/64094
- Status/date: merged / 2026-10-31
- Trace source: `git log --name-only -- <model-files>` found it through `tests/v1/attention/test_deepseek_v4_swa_visible.py`, `vllm/models/deepseek_v41/amd/model.py`, `vllm/models/deepseek_v41/attention.py`; associated commits `138dfa54636c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +120/-9, 148 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/attention.py` modified +14/-8 (22 lines); hunks: -550,15 +550,21 @@ def __init__(; symbols: __init__, touching `__init__`; `vllm/models/deepseek_v41/amd/model.py` modified +3/-1 (4 lines); hunks: -575,7 +575,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, touching `__init__`; `tests/v1/attention/test_deepseek_v4_swa_visible.py` modified +103/-0 (103 lines); hunks: -883,3 +883,106 @@ def common_metadata(seq_lens):; symbols: common_metadata, _StubLinear, __init__, _prefix_replay_attention_cls, touching `common_metadata, _StubLinear, __init__`.
- Code diff details:
  - `vllm/models/deepseek_v41/attention.py` modified +14/-8 (22 lines); hunks: -550,15 +550,21 @@ def __init__(; symbols: __init__
  - `vllm/models/deepseek_v41/amd/model.py` modified +3/-1 (4 lines); hunks: -575,7 +575,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
  - `tests/v1/attention/test_deepseek_v4_swa_visible.py` modified +103/-0 (103 lines); hunks: -883,3 +883,106 @@ def common_metadata(seq_lens):; symbols: common_metadata, _StubLinear, __init__, _prefix_replay_attention_cls
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/attention.py
@@ -550,15 +550,21 @@ def __init__(
+        # CDNA4 (MI350/MI355, gfx950) is where prefix-cache SWA replay is
+        # validated. The AITER sparse-MLA path and the default Triton gather
+        # path both clamp to replay_start. CDNA3 and other ROCm archs have
+        # not been validated, so the sliding-window cache stays in the prefix
+        # cache there. The CDNA version is imported only on ROCm: loading the
+        # ROCm platform resolves the GPU arch and fails when no GPU is visible.
diff -- vllm/models/deepseek_v41/amd/model.py
@@ -575,7 +575,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        # Config flag is the switch: ROCm forces swa_cache_layer.bounded_replay off.
+        # Config flag is the switch. On ROCm, attention forces
+        # swa_cache_layer.bounded_replay off only when the CDNA version is
+        # not 4. CDNA4 keeps the window in bounded replay.
diff -- tests/v1/attention/test_deepseek_v4_swa_visible.py
@@ -883,3 +883,106 @@ def common_metadata(seq_lens):
+class _StubLinear(torch.nn.Module):
+    def __init__(self, *args, **kwargs):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/attention.py` modified +14/-8; `vllm/models/deepseek_v41/amd/model.py` modified +3/-1
  - tests: `tests/v1/attention/test_deepseek_v4_swa_visible.py` modified +103/-0
- Risk and verification: The selected diff files include tests in `tests/v1/attention/test_deepseek_v4_swa_visible.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #63098 - [Feature][DSv4.1] Enable PCP with PP or DP

- Link: https://github.com/vllm-project/vllm/pull/63098
- Status/date: merged / 2026-10-31
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v41_pcp.py`, `vllm/models/deepseek_v41/nvidia/model.py`; associated commits `2b009fc6d149`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +62/-8, 123 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_deepseek_v41_pcp.py` modified +50/-0 (50 lines); hunks: -1,5 +1,6; -13,6 +14,55; symbols: test_pcp_generates_with_pipeline_or_data_parallelism, touching `test_pcp_generates_with_pipeline_or_data_parallelism`; `vllm/models/deepseek_v41/nvidia/model.py` modified +12/-8 (20 lines); hunks: -264,8 +264,7 @@ def _use_sequence_parallel(vllm_config: VllmConfig) -> bool:; -707,14 +706,13 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: _use_sequence_parallel, __init__, forward, touching `_use_sequence_parallel, __init__, forward`.
- Code diff details:
  - `tests/models/test_deepseek_v41_pcp.py` modified +50/-0 (50 lines); hunks: -1,5 +1,6; -13,6 +14,55; symbols: test_pcp_generates_with_pipeline_or_data_parallelism
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +12/-8 (20 lines); hunks: -264,8 +264,7 @@ def _use_sequence_parallel(vllm_config: VllmConfig) -> bool:; -707,14 +706,13 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: _use_sequence_parallel, __init__, forward
- Key code excerpts:

```diff
diff -- tests/models/test_deepseek_v41_pcp.py
@@ -1,5 +1,6 @@
+import os
@@ -13,6 +14,55 @@
+from vllm.platforms import current_platform
+@pytest.mark.distributed(num_gpus=8)
+@pytest.mark.skipif(
+    not current_platform.is_cuda() or current_platform.device_count() < 8,
diff -- vllm/models/deepseek_v41/nvidia/model.py
@@ -264,8 +264,7 @@ def _use_sequence_parallel(vllm_config: VllmConfig) -> bool:
-        parallel_config.pipeline_parallel_size == 1
-        and parallel_config.enable_expert_parallel
+        parallel_config.enable_expert_parallel
@@ -707,14 +706,13 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-            self.parallel_config.pipeline_parallel_size != 1
-            or self.parallel_config.data_parallel_size != 1
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_deepseek_v41_pcp.py` modified +50/-0
  - runtime: `vllm/models/deepseek_v41/nvidia/model.py` modified +12/-8
- Risk and verification: The selected diff files include tests in `tests/models/test_deepseek_v41_pcp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #64804 - [Docs][ROCm] Add DeepSeek-V4.1-Flash MI355X TP8 concurrency-1 AgentX preset

- Link: https://github.com/vllm-project/vllm/pull/64804
- Status/date: merged / 2026-10-31
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; associated commits `3f9d18473869`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +49/-0, 56 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +49/-0 (49 lines); hunks: -1067,6 +1067,55 @@ presets:.
- Code diff details:
  - `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +49/-0 (49 lines); hunks: -1067,6 +1067,55 @@ presets:
- Key code excerpts:

```diff
diff -- recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml
@@ -1067,6 +1067,55 @@ presets:
+  mi355x_agentx_tp8:
+    label: "AgentX TP8 conc 1"
+    hardware: mi355x
+    strategy: single_node_tp
+    # Same checkpoint note as mi355x_agentx: the lane served the 0909 launch
+    # checkpoint, and 1017 shares its format and memory layout.
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +49/-0
- Risk and verification: The matched documentation or recipe is in `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #60543 - [Bugfix][DSv4.1] Autotune the sparse indexer's wq_b GEMM

- Link: https://github.com/vllm-project/vllm/pull/60543
- Status/date: merged / 2026-11-02
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/attention.py`; associated commits `72a340466f0b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +17/-0, 35 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/attention.py` modified +15/-0 (15 lines); hunks: -1610,3 +1610,18 @@ def _wq_b_proj(; symbols: _wq_b_proj, autotune_indexer_wq_b, touching `_wq_b_proj, autotune_indexer_wq_b`.
- Code diff details:
  - `vllm/models/deepseek_v41/attention.py` modified +15/-0 (15 lines); hunks: -1610,3 +1610,18 @@ def _wq_b_proj(; symbols: _wq_b_proj, autotune_indexer_wq_b
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/attention.py
@@ -1610,3 +1610,18 @@ def _wq_b_proj(
+def autotune_indexer_wq_b(model: nn.Module, num_tokens: int) -> None:
+    """Short-context dummy runs skip wq_b, so tune it directly."""
+    for module in model.modules():
+        if isinstance(module, DeepseekV4Indexer):
+            # Run every wq_b: FlashInfer keys on op, runner, shapes and dtype,
+            # and skips profiling on a cache hit, so duplicates are cheap.
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/attention.py` modified +15/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/attention.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #64816 - [Perf][DSv4.1] Vectorize first-layer HC expansion copy

- Link: https://github.com/vllm-project/vllm/pull/64816
- Status/date: merged / 2026-11-02
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/nvidia/model.py`, `vllm/models/deepseek_v41/nvidia/ops/mhc.py`; associated commits `ea836290a716`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +69/-1, 106 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/ops/mhc.py` modified +33/-0 (33 lines); hunks: -19,6 +19,7; -320,3 +321,35 @@ def mhc_shifted_post_pre(; symbols: mhc_shifted_post_pre, _hc_expand_kernel, hc_expand, touching `mhc_shifted_post_pre, _hc_expand_kernel, hc_expand`; `vllm/models/deepseek_v41/nvidia/model.py` modified +2/-1 (3 lines); hunks: -110,6 +110,7; -527,7 +528,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/ops/mhc.py` modified +33/-0 (33 lines); hunks: -19,6 +19,7; -320,3 +321,35 @@ def mhc_shifted_post_pre(; symbols: mhc_shifted_post_pre, _hc_expand_kernel, hc_expand
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +2/-1 (3 lines); hunks: -110,6 +110,7; -527,7 +528,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/ops/mhc.py
@@ -19,6 +19,7 @@
+from vllm.triton_utils import tl, triton
@@ -320,3 +321,35 @@ def mhc_shifted_post_pre(
+@triton.jit
+def _hc_expand_kernel(
+    x,
+    out,
diff -- vllm/models/deepseek_v41/nvidia/model.py
@@ -110,6 +110,7 @@
+    hc_expand,
@@ -527,7 +528,7 @@ def forward(
-                residual = x.unsqueeze(1).expand(-1, self.hc_mult, -1).contiguous()
+                residual = hc_expand(x, self.hc_mult)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/ops/mhc.py` modified +33/-0; `vllm/models/deepseek_v41/nvidia/model.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/nvidia/ops/mhc.py`, `vllm/models/deepseek_v41/nvidia/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #64971 - [Bugfix][Frontend] Fix tool_reference results on DeepSeek V4.1 and /v1/messages

- Link: https://github.com/vllm-project/vllm/pull/64971
- Status/date: merged / 2026-11-02
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tokenizers_/test_deepseek_v41.py`, `vllm/tokenizers/deepseek_v41.py`; associated commits `c215f1483524`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +150/-11, 224 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tokenizers_/test_deepseek_v41.py` modified +18/-0 (18 lines); hunks: -263,6 +263,24 @@ def test_unsupported_media_is_a_request_error():; symbols: test_unsupported_media_is_a_request_error, test_tool_references_render_as_tool_names, render_with_media, touching `test_unsupported_media_is_a_request_error, test_tool_references_render_as_tool_names, render_with_media`; `vllm/tokenizers/deepseek_v41.py` modified +7/-1 (8 lines); hunks: -29,7 +29,7 @@ def _normalize_messages(; -54,12 +54,18 @@ def _normalize_messages(; symbols: _normalize_messages, touching `_normalize_messages`.
- Code diff details:
  - `tests/tokenizers_/test_deepseek_v41.py` modified +18/-0 (18 lines); hunks: -263,6 +263,24 @@ def test_unsupported_media_is_a_request_error():; symbols: test_unsupported_media_is_a_request_error, test_tool_references_render_as_tool_names, render_with_media
  - `vllm/tokenizers/deepseek_v41.py` modified +7/-1 (8 lines); hunks: -29,7 +29,7 @@ def _normalize_messages(; -54,12 +54,18 @@ def _normalize_messages(; symbols: _normalize_messages
- Key code excerpts:

```diff
diff -- tests/tokenizers_/test_deepseek_v41.py
@@ -263,6 +263,24 @@ def test_unsupported_media_is_a_request_error():
+def test_tool_references_render_as_tool_names():
+    messages = [
+        {"role": "assistant", "tool_calls": [tool_call("tool_search")]},
+        {
+            "role": "tool",
+            "tool_call_id": "tool_search",
diff -- vllm/tokenizers/deepseek_v41.py
@@ -29,7 +29,7 @@ def _normalize_messages(
-    # and ValueError (400) instead of the reference's asserts.
+    # tool_reference, and ValueError (400) instead of the reference's asserts.
@@ -54,12 +54,18 @@ def _normalize_messages(
+                elif part_type == "tool_reference":
+                    # The system prompt already lists every tool, deferred
+                    # ones included, so the name is all the model needs.
```

- Extracted files (not manually reviewed):
  - tests: `tests/tokenizers_/test_deepseek_v41.py` modified +18/-0
  - runtime: `vllm/tokenizers/deepseek_v41.py` modified +7/-1
- Risk and verification: The selected diff files include tests in `tests/tokenizers_/test_deepseek_v41.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #63892 - [ROCm][Perf][DSv4.1] Mono: batch TP4 K2's X8 copies, load its push's peer bases late

- Link: https://github.com/vllm-project/vllm/pull/63892
- Status/date: merged / 2026-11-02
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_dsv41_mono_numerics.py`, `vllm/models/deepseek_v41/amd/mono/layer.py`, `vllm/models/deepseek_v41/amd/mono/stages/moe.py`; associated commits `cc6977482034`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +36/-1, 95 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_dsv41_mono_numerics.py` modified +20/-0 (20 lines); hunks: -16,6 +16,9; -570,6 +573,23 @@ def test_mono_decode_layer_matches_vllm(monkeypatch: pytest...; symbols: test_mono_decode_layer_matches_vllm, test_mono_decode_k2_tp4_no_scratch, touching `test_mono_decode_layer_matches_vllm, test_mono_decode_k2_tp4_no_scratch`; `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +14/-1 (15 lines); hunks: -1069,9 +1069,16 @@ def load_x8_rows(c, words_mb, codes_mb, xl, xsl, token_of...; -1085,6 +1092,9 @@ def load_x8_rows(c, words_mb, codes_mb, xl, xsl, token_of,...; symbols: load_x8_rows, stage_down, moe_context, touching `load_x8_rows, stage_down, moe_context`; `vllm/models/deepseek_v41/amd/mono/layer.py` modified +2/-0 (2 lines); hunks: -631,6 +631,7 @@ def mark(point, core_clock=False):; -859,6 +860,7 @@ def push(t, col, v0, v1):; symbols: mark, push, touching `mark, push`.
- Code diff details:
  - `tests/models/test_dsv41_mono_numerics.py` modified +20/-0 (20 lines); hunks: -16,6 +16,9; -570,6 +573,23 @@ def test_mono_decode_layer_matches_vllm(monkeypatch: pytest...; symbols: test_mono_decode_layer_matches_vllm, test_mono_decode_k2_tp4_no_scratch
  - `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +14/-1 (15 lines); hunks: -1069,9 +1069,16 @@ def load_x8_rows(c, words_mb, codes_mb, xl, xsl, token_of...; -1085,6 +1092,9 @@ def load_x8_rows(c, words_mb, codes_mb, xl, xsl, token_of,...; symbols: load_x8_rows, stage_down, moe_context
  - `vllm/models/deepseek_v41/amd/mono/layer.py` modified +2/-0 (2 lines); hunks: -631,6 +631,7 @@ def mark(point, core_clock=False):; -859,6 +860,7 @@ def push(t, col, v0, v1):; symbols: mark, push
- Key code excerpts:

```diff
diff -- tests/models/test_dsv41_mono_numerics.py
@@ -16,6 +16,9 @@
+import shutil
+import subprocess
@@ -570,6 +573,23 @@ def test_mono_decode_layer_matches_vllm(monkeypatch: pytest.MonkeyPatch, tp: int
+@pytest.mark.skipif(not _on_cdna4(), reason="the mono kernels target CDNA4")
+@pytest.mark.skipif(not shutil.which("llvm-objdump"), reason="needs llvm-objdump")
+def test_mono_decode_k2_tp4_no_scratch(monkeypatch: pytest.MonkeyPatch):
diff -- vllm/models/deepseek_v41/amd/mono/stages/moe.py
@@ -1069,9 +1069,16 @@ def load_x8_rows(c, words_mb, codes_mb, xl, xsl, token_of, live):
+    got, x8all = [], c["push_bases"] and not GFX942 and isinstance(live, int)
-        for i in range_constexpr(-(-TILE * quads // THREADS)):
+        for i in range_constexpr(-(-live * quads // THREADS) if x8all else 0):
+            q = fx.Uint32(fx.min(tid + THREADS * i, live * quads - 1))
+            row = fx.Int32(q // quads)
+            r, off = rsrc(c[mb].value), token_of(row) * width + fx.Int32(q % quads) * 4
diff -- vllm/models/deepseek_v41/amd/mono/layer.py
@@ -631,6 +631,7 @@ def mark(point, core_clock=False):
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_dsv41_mono_numerics.py` modified +20/-0
  - runtime: `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +14/-1; `vllm/models/deepseek_v41/amd/mono/layer.py` modified +2/-0
- Risk and verification: The selected diff files include tests in `tests/models/test_dsv41_mono_numerics.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #64589 - [Docs] Add DeepSeek-V4.1-Flash MI325X AgentX preset

- Link: https://github.com/vllm-project/vllm/pull/64589
- Status/date: merged / 2026-11-02
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; associated commits `542bc671b713`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +207/-0, 214 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +207/-0 (207 lines); hunks: -892,6 +892,213 @@ presets:.
- Code diff details:
  - `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +207/-0 (207 lines); hunks: -892,6 +892,213 @@ presets:
- Key code excerpts:

```diff
diff -- recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml
@@ -892,6 +892,213 @@ presets:
+  mi325x_agentx:
+    label: "AgentX TP8 / TP4 / TP2"
+    hardware: mi325x
+    strategy: single_node_tp
+    variants: [fp8]
+    workload: "Agentic (InferenceX AgentX)"
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +207/-0
- Risk and verification: The matched documentation or recipe is in `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #64815 - [Perf][MXFP8] Keep DeepSeek-V4.1 fusions on the torch._scaled_mm kernel

- Link: https://github.com/vllm-project/vllm/pull/64815
- Status/date: merged / 2026-11-02
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/common/ops/query_quant.py`, `vllm/models/deepseek_v41/nvidia/ops/o_proj.py`; associated commits `b5814faa25cf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +42/-7, 129 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/common/ops/query_quant.py` modified +8/-1 (9 lines); hunks: -140,12 +140,19 @@ def can_fuse_query_quant(linears: list[torch.nn.Module]) -...; symbols: can_fuse_query_quant, touching `can_fuse_query_quant`; `vllm/models/deepseek_v41/nvidia/ops/o_proj.py` modified +3/-1 (4 lines); hunks: -10,6 +10,7; -38,7 +39,8 @@ def _can_fuse_wo_a(layer: nn.Module) -> bool:; symbols: _can_fuse_wo_a, touching `_can_fuse_wo_a`.
- Code diff details:
  - `vllm/models/deepseek_v41/common/ops/query_quant.py` modified +8/-1 (9 lines); hunks: -140,12 +140,19 @@ def can_fuse_query_quant(linears: list[torch.nn.Module]) -...; symbols: can_fuse_query_quant
  - `vllm/models/deepseek_v41/nvidia/ops/o_proj.py` modified +3/-1 (4 lines); hunks: -10,6 +10,7; -38,7 +39,8 @@ def _can_fuse_wo_a(layer: nn.Module) -> bool:; symbols: _can_fuse_wo_a
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/common/ops/query_quant.py
@@ -140,12 +140,19 @@ def can_fuse_query_quant(linears: list[torch.nn.Module]) -> bool:
+    from vllm.model_executor.kernels.linear.mxfp8.pytorch import (
+        TorchMxFp8LinearKernel,
+    )
-        in (FlashInferCutedslMxfp8LinearKernel, FlashInferCutlassMxfp8LinearKernel)
+        in (
+            FlashInferCutedslMxfp8LinearKernel,
diff -- vllm/models/deepseek_v41/nvidia/ops/o_proj.py
@@ -10,6 +10,7 @@
+from vllm.model_executor.kernels.linear.mxfp8.pytorch import TorchMxFp8LinearKernel
@@ -38,7 +39,8 @@ def _can_fuse_wo_a(layer: nn.Module) -> bool:
-            getattr(method, "kernel", None), FlashInferCutedslMxfp8LinearKernel
+            getattr(method, "kernel", None),
+            (FlashInferCutedslMxfp8LinearKernel, TorchMxFp8LinearKernel),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/common/ops/query_quant.py` modified +8/-1; `vllm/models/deepseek_v41/nvidia/ops/o_proj.py` modified +3/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/common/ops/query_quant.py`, `vllm/models/deepseek_v41/nvidia/ops/o_proj.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #62632 - [Perf][Kernel][DSv4.1] Copy-based Q zero-pad for large eager mega-attention steps

- Link: https://github.com/vllm-project/vllm/pull/62632
- Status/date: merged / 2026-11-02
- Trace source: `git log --name-only -- <model-files>` found it through `tests/kernels/test_fused_deepseek_v4_qnorm_rope_kv_insert.py`, `vllm/models/deepseek_v41/attention.py`, `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py`; associated commits `28dd9c36b5fa`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +167/-3, 254 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/attention.py` modified +108/-1 (109 lines); hunks: -60,6 +60,12; -90,6 +96,78; symbols: _pad_interleaved_q_kernel, _pad_interleaved_q_warmup_inputs, _pad_interleaved_q, _replace_layer_index, touching `_pad_interleaved_q_kernel, _pad_interleaved_q_warmup_inputs, _pad_interleaved_q`; `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` modified +2/-2 (4 lines); hunks: -5,7 +5,7; -282,7 +282,7 @@ def forward_mqa(; symbols: forward_mqa, touching `forward_mqa`; `tests/kernels/test_fused_deepseek_v4_qnorm_rope_kv_insert.py` modified +56/-0 (56 lines); hunks: -715,6 +715,62 @@ def run(q_in, is_q_interleaved):; symbols: run, test_q_interleaved_pad_copy_matches_fused_insert, insert, touching `run, test_q_interleaved_pad_copy_matches_fused_insert, insert`.
- Code diff details:
  - `vllm/models/deepseek_v41/attention.py` modified +108/-1 (109 lines); hunks: -60,6 +60,12; -90,6 +96,78; symbols: _pad_interleaved_q_kernel, _pad_interleaved_q_warmup_inputs, _pad_interleaved_q, _replace_layer_index
  - `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` modified +2/-2 (4 lines); hunks: -5,7 +5,7; -282,7 +282,7 @@ def forward_mqa(; symbols: forward_mqa
  - `tests/kernels/test_fused_deepseek_v4_qnorm_rope_kv_insert.py` modified +56/-0 (56 lines); hunks: -715,6 +715,62 @@ def run(q_in, is_q_interleaved):; symbols: run, test_q_interleaved_pad_copy_matches_fused_insert, insert
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/attention.py
@@ -60,6 +60,12 @@
+from vllm.model_executor.warmup.jit_warmup_triton_helper import (
+    DispatchSpec,
+    TritonWarmupTensor,
+    triton_kernel_dispatcher_with_warmup,
+)
+from vllm.models.deepseek_v41.common.ops.fused_layout import Q_CHUNK
diff -- vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py
@@ -5,7 +5,7 @@
-leaving the fused KV insert only the zero-pad to the kernel's head count -- and
+leaving Q only the zero-pad to the kernel's head count -- and
@@ -282,7 +282,7 @@ def forward_mqa(
-        # q was zero-padded to the kernel's head count by the fused KV insert.
+        # _fused_qnorm_rope_kv_insert zero-padded q to the kernel's head count.
diff -- tests/kernels/test_fused_deepseek_v4_qnorm_rope_kv_insert.py
@@ -715,6 +715,62 @@ def run(q_in, is_q_interleaved):
+@pytest.mark.parametrize("num_tokens", [17, 1024, 2049])
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/attention.py` modified +108/-1; `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` modified +2/-2
  - tests: `tests/kernels/test_fused_deepseek_v4_qnorm_rope_kv_insert.py` modified +56/-0
- Risk and verification: The selected diff files include tests in `tests/kernels/test_fused_deepseek_v4_qnorm_rope_kv_insert.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #64442 - [Perf][DSpark][DSv4.1] Fuse the Markov sampling loop on NVIDIA by inverse CDF

- Link: https://github.com/vllm-project/vllm/pull/64442
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/deepseek_v41/nvidia/test_fused_markov.py`, `vllm/models/deepseek_v41/nvidia/dspark.py`, `vllm/models/deepseek_v41/nvidia/ops/fused_markov.py`; associated commits `3d18166d453a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +313/-0, 343 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/ops/fused_markov.py` added +203/-0 (203 lines); hunks: -0,0 +1,203; symbols: _markov_sample_kernel, _markov_select_kernel, FusedMarkovSampler, __init__, touching `_markov_sample_kernel, _markov_select_kernel, FusedMarkovSampler`; `tests/models/deepseek_v41/nvidia/test_fused_markov.py` added +88/-0 (88 lines); hunks: -0,0 +1,88; symbols: _sample, test_greedy_and_cache_match_loop, test_sampled_tokens_follow_softmax, touching `_sample, test_greedy_and_cache_match_loop, test_sampled_tokens_follow_softmax`; `vllm/models/deepseek_v41/nvidia/dspark.py` modified +20/-0 (20 lines); hunks: -64,6 +64,7; -320,6 +321,25 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/ops/fused_markov.py` added +203/-0 (203 lines); hunks: -0,0 +1,203; symbols: _markov_sample_kernel, _markov_select_kernel, FusedMarkovSampler, __init__
  - `tests/models/deepseek_v41/nvidia/test_fused_markov.py` added +88/-0 (88 lines); hunks: -0,0 +1,88; symbols: _sample, test_greedy_and_cache_match_loop, test_sampled_tokens_follow_softmax
  - `vllm/models/deepseek_v41/nvidia/dspark.py` modified +20/-0 (20 lines); hunks: -64,6 +64,7; -320,6 +321,25 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/ops/fused_markov.py
@@ -0,0 +1,203 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""DSpark's sequential Markov sampling as the bias GEMM plus two kernels a step.
+Tokens are drawn by inverse CDF of softmax(cached logits / temperature), one exp
+per logit instead of Gumbel-max's hash and two logs; temperature 0 is argmax."""
+import torch
diff -- tests/models/deepseek_v41/nvidia/test_fused_markov.py
@@ -0,0 +1,88 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""DeepSeek-V4.1's fused DSpark Markov sampling against DSparkSpeculator's loop:
+greedy tokens and the cached logits match, sampled tokens follow the softmax."""
+from types import SimpleNamespace
+import pytest
diff -- vllm/models/deepseek_v41/nvidia/dspark.py
@@ -64,6 +64,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/ops/fused_markov.py` added +203/-0; `vllm/models/deepseek_v41/nvidia/dspark.py` modified +20/-0
  - tests: `tests/models/deepseek_v41/nvidia/test_fused_markov.py` added +88/-0
- Risk and verification: The selected diff files include tests in `tests/models/deepseek_v41/nvidia/test_fused_markov.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #62802 - [EPD] Support DeepSeek-V4.1 image metadata-only inputs

- Link: https://github.com/vllm-project/vllm/pull/62802
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_deepseek_v4_vl.py`, `tests/tokenizers_/test_deepseek_v41.py`, `vllm/models/deepseek_v41/amd/vl_model.py`, `vllm/models/deepseek_v41/common/mm_preprocess.py`, `vllm/models/deepseek_v41/nvidia/vl_model.py` and 7 files; associated commits `67791dd94d95`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +293/-30, 466 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/processing/test_deepseek_v4_vl.py` modified +190/-0 (190 lines); hunks: -2,14 +2,32; -65,3 +83,175 @@ def test_get_image_size_with_most_features_respects_max_wh_r...; symbols: test_get_image_size_with_most_features_respects_max_wh_ratio, test_v41_image_metadata_only_roundtrip, unexpected_preprocessing, test_v41_renderer_keeps_metadata_when_image_order_is_unchanged, touching `test_get_image_size_with_most_features_respects_max_wh_ratio, test_v41_image_metadata_only_roundtrip, unexpected_preprocessing`; `vllm/models/deepseek_v41/common/mm_preprocess.py` modified +57/-23 (80 lines); hunks: -29,7 +29,12; -246,15 +251,62 @@ def __call__(; symbols: __call__, _get_image_fields, DeepseekV4VLMultiModalDataParser, _parse_image_data, touching `__call__, _get_image_fields, DeepseekV4VLMultiModalDataParser`; `vllm/models/deepseek_v41/amd/vl_model.py` modified +9/-1 (10 lines); hunks: -49,6 +49,7; -157,7 +158,7 @@ class DeepseekV41ForCausalLM(; symbols: DeepseekV41ForCausalLM, get_placeholder_str, _process_image_input, embed_multimodal, touching `DeepseekV41ForCausalLM, get_placeholder_str, _process_image_input`; `vllm/models/deepseek_v41/nvidia/vl_model.py` modified +9/-1 (10 lines); hunks: -49,6 +49,7; -139,7 +140,7 @@ class DeepseekV41ForCausalLM(; symbols: DeepseekV41ForCausalLM, get_placeholder_str, _process_image_input, embed_multimodal, touching `DeepseekV41ForCausalLM, get_placeholder_str, _process_image_input`.
- Code diff details:
  - `tests/models/multimodal/processing/test_deepseek_v4_vl.py` modified +190/-0 (190 lines); hunks: -2,14 +2,32; -65,3 +83,175 @@ def test_get_image_size_with_most_features_respects_max_wh_r...; symbols: test_get_image_size_with_most_features_respects_max_wh_ratio, test_v41_image_metadata_only_roundtrip, unexpected_preprocessing, test_v41_renderer_keeps_metadata_when_image_order_is_unchanged
  - `vllm/models/deepseek_v41/common/mm_preprocess.py` modified +57/-23 (80 lines); hunks: -29,7 +29,12; -246,15 +251,62 @@ def __call__(; symbols: __call__, _get_image_fields, DeepseekV4VLMultiModalDataParser, _parse_image_data
  - `vllm/models/deepseek_v41/amd/vl_model.py` modified +9/-1 (10 lines); hunks: -49,6 +49,7; -157,7 +158,7 @@ class DeepseekV41ForCausalLM(; symbols: DeepseekV41ForCausalLM, get_placeholder_str, _process_image_input, embed_multimodal
  - `vllm/models/deepseek_v41/nvidia/vl_model.py` modified +9/-1 (10 lines); hunks: -49,6 +49,7; -139,7 +140,7 @@ class DeepseekV41ForCausalLM(; symbols: DeepseekV41ForCausalLM, get_placeholder_str, _process_image_input, embed_multimodal
  - `vllm/tokenizers/deepseek_v41.py` modified +7/-2 (9 lines); hunks: -50,7 +50,12 @@ def _normalize_messages(; -142,6 +147,6 @@ def __reduce__(self):; symbols: _normalize_messages, __reduce__, DeepseekV41Tokenizer, from_pretrained
- Key code excerpts:

```diff
diff -- tests/models/multimodal/processing/test_deepseek_v4_vl.py
@@ -2,14 +2,32 @@
+import json
+from typing import cast
+import pytest
+import torch
+from tests.models.utils import build_model_context
+from vllm.config import VllmConfig
diff -- vllm/models/deepseek_v41/common/mm_preprocess.py
@@ -29,7 +29,12 @@
-from vllm.multimodal.parse import ImageSize, MultiModalDataItems
+from vllm.multimodal.parse import (
+    DictEmbeddingItems,
+    ImageSize,
+    MultiModalDataItems,
+    MultiModalDataParser,
diff -- vllm/models/deepseek_v41/amd/vl_model.py
@@ -49,6 +49,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/processing/test_deepseek_v4_vl.py` modified +190/-0; `tests/tokenizers_/test_deepseek_v41.py` modified +5/-1
  - runtime: `vllm/models/deepseek_v41/common/mm_preprocess.py` modified +57/-23; `vllm/models/deepseek_v41/amd/vl_model.py` modified +9/-1; `vllm/models/deepseek_v41/nvidia/vl_model.py` modified +9/-1; `vllm/tokenizers/deepseek_v41.py` modified +7/-2; `vllm/renderers/deepseek_v4.py` modified +16/-2
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/processing/test_deepseek_v4_vl.py`, `tests/tokenizers_/test_deepseek_v41.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #64974 - [Refactor][DSv4.1] Remove duplicated code

- Link: https://github.com/vllm-project/vllm/pull/64974
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v4/attention.py`, `vllm/models/deepseek_v4/common/ops/cache_utils.py`, `vllm/models/deepseek_v4/nvidia/flashinfer_sparse.py`, `vllm/models/deepseek_v41/attention.py`, `vllm/models/deepseek_v41/common/ops/cache_utils.py` and 8 files; associated commits `45d0ac9ee197`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +57/-328, 737 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +11/-159 (170 lines); hunks: -30,6 +30,10; -56,131 +60,6; symbols: quantize_and_insert_k_kernel, _quantize_and_insert_k_mxfp8_kernel, combine_topk_swa_indices, _hf_config_int, touching `quantize_and_insert_k_kernel, _quantize_and_insert_k_mxfp8_kernel, combine_topk_swa_indices`; `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` modified +13/-67 (80 lines); hunks: -9,6 +9,12; -33,72 +39,12; symbols: _get_flashinfer_dsv4_workspace, _packed_block_span, _pad_to_supported_q_heads, _required_sm120_sparse_topk, touching `_get_flashinfer_dsv4_workspace, _packed_block_span, _pad_to_supported_q_heads`; `vllm/models/deepseek_v41/nvidia/model.py` modified +4/-41 (45 lines); hunks: -54,7 +54,6; -76,13 +75,14; symbols: _make_deepseek_v4_weights_mapper, DeepseekV4MixtureOfExperts, extract_moe_parameters, update_physical_experts_metadata, touching `_make_deepseek_v4_weights_mapper, DeepseekV4MixtureOfExperts, extract_moe_parameters`; `vllm/models/deepseek_v4/common/ops/cache_utils.py` modified +9/-23 (32 lines); hunks: -806,17 +806,6 @@ def combine_topk_swa_indices(; -960,12 +949,9 @@ def dispatch( # type: ignore[override]; symbols: combine_topk_swa_indices, _hf_config_int, _scheduler_config_int, CombineTopkSwaIndicesKernel, touching `combine_topk_swa_indices, _hf_config_int, _scheduler_config_int`.
- Code diff details:
  - `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +11/-159 (170 lines); hunks: -30,6 +30,10; -56,131 +60,6; symbols: quantize_and_insert_k_kernel, _quantize_and_insert_k_mxfp8_kernel, combine_topk_swa_indices, _hf_config_int
  - `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` modified +13/-67 (80 lines); hunks: -9,6 +9,12; -33,72 +39,12; symbols: _get_flashinfer_dsv4_workspace, _packed_block_span, _pad_to_supported_q_heads, _required_sm120_sparse_topk
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +4/-41 (45 lines); hunks: -54,7 +54,6; -76,13 +75,14; symbols: _make_deepseek_v4_weights_mapper, DeepseekV4MixtureOfExperts, extract_moe_parameters, update_physical_experts_metadata
  - `vllm/models/deepseek_v4/common/ops/cache_utils.py` modified +9/-23 (32 lines); hunks: -806,17 +806,6 @@ def combine_topk_swa_indices(; -960,12 +949,9 @@ def dispatch( # type: ignore[override]; symbols: combine_topk_swa_indices, _hf_config_int, _scheduler_config_int, CombineTopkSwaIndicesKernel
  - `vllm/models/deepseek_v4/nvidia/flashinfer_sparse.py` modified +11/-11 (22 lines); hunks: -47,7 +47,7; -59,7 +59,7 @@ def _get_flashinfer_dsv4_workspace(device: torch.device) -> to...; symbols: _get_flashinfer_dsv4_workspace, get_flashinfer_dsv4_workspace, _packed_block_span, packed_block_span
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/common/ops/cache_utils.py
@@ -30,6 +30,10 @@
+from vllm.models.deepseek_v4.common.ops.cache_utils import (
+    quantize_and_insert_k_kernel,
+    remap_flashinfer_index,
+)
@@ -56,131 +60,6 @@
-@triton.jit
diff -- vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py
@@ -9,6 +9,12 @@
+from vllm.models.deepseek_v4.nvidia.flashinfer_sparse import (
+    get_flashinfer_dsv4_workspace,
+    packed_block_span,
+    pad_to_supported_q_heads,
+    required_sm120_sparse_topk,
+)
diff -- vllm/models/deepseek_v41/nvidia/model.py
@@ -54,7 +54,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +11/-159; `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` modified +13/-67; `vllm/models/deepseek_v41/nvidia/model.py` modified +4/-41; `vllm/models/deepseek_v4/common/ops/cache_utils.py` modified +9/-23; `vllm/models/deepseek_v4/nvidia/flashinfer_sparse.py` modified +11/-11; `vllm/models/deepseek_v41/attention.py` modified +2/-20
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/common/ops/cache_utils.py`, `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py`, `vllm/models/deepseek_v41/nvidia/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #57245 - [LoRA] Add DeepSeek V4.1 language-model adapter support

- Link: https://github.com/vllm-project/vllm/pull/57245
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `tests/v1/attention/test_deepseek_v4_swa_visible.py`, `vllm/models/deepseek_v41/attention.py`, `vllm/models/deepseek_v41/compressor.py`, `vllm/models/deepseek_v41/nvidia/model.py`, `vllm/models/deepseek_v41/nvidia/ops/o_proj.py` and 6 files; associated commits `a5d8174ea05f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +562/-13, 780 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/model.py` modified +19/-2 (21 lines); hunks: -238,6 +238,12 @@ def _select_dsv4_attn_cls(vllm_config: VllmConfig) -> type[...; -254,7 +260,9 @@ def _select_dsv4_attn_cls(vllm_config: VllmConfig) -> type[D...; symbols: _select_dsv4_attn_cls, maybe_init_gemm_rs, __init__, load_weights, touching `_select_dsv4_attn_cls, maybe_init_gemm_rs, __init__`; `vllm/models/deepseek_v41/nvidia/vl_model.py` modified +20/-0 (20 lines); hunks: -27,9 +27,11; -122,6 +124,7 @@ class DeepseekV41ForCausalLM(; symbols: DeepseekV41ForCausalLM, get_mtp_target_hidden_states, load_weights, get_mm_mapping, touching `DeepseekV41ForCausalLM, get_mtp_target_hidden_states, load_weights`; `vllm/models/deepseek_v41/attention.py` modified +4/-6 (10 lines); hunks: -66,6 +66,7; -447,9 +448,10 @@ def __init__(; symbols: __init__, _run_parallel_input_projections, compressor_kv_score, touching `__init__, _run_parallel_input_projections, compressor_kv_score`; `vllm/models/deepseek_v41/compressor.py` modified +9/-1 (10 lines); hunks: -271,6 +271,14 @@ def get_attn_backend(self) -> type[AttentionBackend]:; -321,7 +329,7 @@ def __init__(; symbols: get_attn_backend, DeepseekV4CompressorKVScoreLinear, forward, DeepseekCompressor, touching `get_attn_backend, DeepseekV4CompressorKVScoreLinear, forward`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +19/-2 (21 lines); hunks: -238,6 +238,12 @@ def _select_dsv4_attn_cls(vllm_config: VllmConfig) -> type[...; -254,7 +260,9 @@ def _select_dsv4_attn_cls(vllm_config: VllmConfig) -> type[D...; symbols: _select_dsv4_attn_cls, maybe_init_gemm_rs, __init__, load_weights
  - `vllm/models/deepseek_v41/nvidia/vl_model.py` modified +20/-0 (20 lines); hunks: -27,9 +27,11; -122,6 +124,7 @@ class DeepseekV41ForCausalLM(; symbols: DeepseekV41ForCausalLM, get_mtp_target_hidden_states, load_weights, get_mm_mapping
  - `vllm/models/deepseek_v41/attention.py` modified +4/-6 (10 lines); hunks: -66,6 +66,7; -447,9 +448,10 @@ def __init__(; symbols: __init__, _run_parallel_input_projections, compressor_kv_score
  - `vllm/models/deepseek_v41/compressor.py` modified +9/-1 (10 lines); hunks: -271,6 +271,14 @@ def get_attn_backend(self) -> type[AttentionBackend]:; -321,7 +329,7 @@ def __init__(; symbols: get_attn_backend, DeepseekV4CompressorKVScoreLinear, forward, DeepseekCompressor
  - `vllm/models/deepseek_v41/nvidia/ops/o_proj.py` modified +6/-4 (10 lines); hunks: -16,7 +16,6; -32,6 +31,10 @@ def _fused_wo_a_max_tokens(layer: nn.Module) -> int:; symbols: _fused_wo_a_max_tokens, _can_fuse_wo_a, dsv41_o_proj
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/model.py
@@ -238,6 +238,12 @@ def _select_dsv4_attn_cls(vllm_config: VllmConfig) -> type[DeepseekV4Attention]:
+        # FlashMLA mega attention reads the grouped ``wo_a`` weight directly
+        # from its fused quantized output. LoRA wraps that layer after model
+        # construction, so use the split-KV path whose grouped projection
+        # explicitly applies the adapter delta.
+        if vllm_config.lora_config is not None:
+            return DeepseekV4FlashMLAAttention
diff -- vllm/models/deepseek_v41/nvidia/vl_model.py
@@ -27,9 +27,11 @@
+    SupportsLoRA,
+from vllm.model_executor.models.module_mapping import MultiModelKeys
@@ -122,6 +124,7 @@ class DeepseekV41ForCausalLM(
+    SupportsLoRA,
@@ -133,6 +136,15 @@ class DeepseekV41ForCausalLM(
+    packed_modules_mapping = {
diff -- vllm/models/deepseek_v41/attention.py
@@ -66,6 +66,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/model.py` modified +19/-2; `vllm/models/deepseek_v41/nvidia/vl_model.py` modified +20/-0; `vllm/models/deepseek_v41/attention.py` modified +4/-6; `vllm/models/deepseek_v41/compressor.py` modified +9/-1; `vllm/models/deepseek_v41/nvidia/ops/o_proj.py` modified +6/-4
  - tests: `tests/v1/attention/test_deepseek_v4_swa_visible.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/v1/attention/test_deepseek_v4_swa_visible.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65030 - [Perf][Model] DeepSeek V4/V4.1 Vision: encode a call's images in packed passes

- Link: https://github.com/vllm-project/vllm/pull/65030
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v4/common/vision.py`, `vllm/models/deepseek_v4/common/vl_model.py`, `vllm/models/deepseek_v41/amd/vl_model.py`, `vllm/models/deepseek_v41/nvidia/vl_model.py`; associated commits `0eeae6a47333`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +71/-54, 188 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v4/common/vision.py` modified +53/-0 (53 lines); hunks: -39,6 +39,7; -393,6 +394,58 @@ def forward_packed(; symbols: _compute_vision_cos_sin, forward_packed, encode_images, run_dp_sharded_vision_tower, touching `_compute_vision_cos_sin, forward_packed, encode_images`; `vllm/models/deepseek_v4/common/vl_model.py` modified +10/-34 (44 lines); hunks: -48,7 +48,7; -201,20 +201,6 @@ def _parse_and_validate_image_input(self, **kwargs: object)...; symbols: _make_deepseek_v4_vl_weights_mapper, _parse_and_validate_image_input, _encode_image, _process_image_input, touching `_make_deepseek_v4_vl_weights_mapper, _parse_and_validate_image_input, _encode_image`; `vllm/models/deepseek_v41/amd/vl_model.py` modified +4/-10 (14 lines); hunks: -39,6 +39,7; -238,16 +239,9 @@ def _process_image_input(; symbols: _process_image_input, touching `_process_image_input`; `vllm/models/deepseek_v41/nvidia/vl_model.py` modified +4/-10 (14 lines); hunks: -39,6 +39,7; -220,16 +221,9 @@ def _process_image_input(; symbols: _process_image_input, touching `_process_image_input`.
- Code diff details:
  - `vllm/models/deepseek_v4/common/vision.py` modified +53/-0 (53 lines); hunks: -39,6 +39,7; -393,6 +394,58 @@ def forward_packed(; symbols: _compute_vision_cos_sin, forward_packed, encode_images, run_dp_sharded_vision_tower
  - `vllm/models/deepseek_v4/common/vl_model.py` modified +10/-34 (44 lines); hunks: -48,7 +48,7; -201,20 +201,6 @@ def _parse_and_validate_image_input(self, **kwargs: object)...; symbols: _make_deepseek_v4_vl_weights_mapper, _parse_and_validate_image_input, _encode_image, _process_image_input
  - `vllm/models/deepseek_v41/amd/vl_model.py` modified +4/-10 (14 lines); hunks: -39,6 +39,7; -238,16 +239,9 @@ def _process_image_input(; symbols: _process_image_input
  - `vllm/models/deepseek_v41/nvidia/vl_model.py` modified +4/-10 (14 lines); hunks: -39,6 +39,7; -220,16 +221,9 @@ def _process_image_input(; symbols: _process_image_input
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v4/common/vision.py
@@ -39,6 +39,7 @@
+from vllm.v1.attention.backends.registry import AttentionBackendEnum
@@ -393,6 +394,58 @@ def forward_packed(
+def encode_images(
+    vision_model: DeepseekV4ViT,
+    aligner: DeepseekV4Aligner,
+    patches: torch.Tensor,
diff -- vllm/models/deepseek_v4/common/vl_model.py
@@ -48,7 +48,7 @@
-from .vision import DeepseekV4Aligner, DeepseekV4ViT
+from .vision import DeepseekV4Aligner, DeepseekV4ViT, encode_images
@@ -201,20 +201,6 @@ def _parse_and_validate_image_input(self, **kwargs: object) -> dict | None:
-    def _encode_image(
-        self,
-        patches: torch.Tensor,
diff -- vllm/models/deepseek_v41/amd/vl_model.py
@@ -39,6 +39,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v4/common/vision.py` modified +53/-0; `vllm/models/deepseek_v4/common/vl_model.py` modified +10/-34; `vllm/models/deepseek_v41/amd/vl_model.py` modified +4/-10; `vllm/models/deepseek_v41/nvidia/vl_model.py` modified +4/-10
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v4/common/vision.py`, `vllm/models/deepseek_v4/common/vl_model.py`, `vllm/models/deepseek_v41/amd/vl_model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #62633 - [Perf][Kernel][DSv4.1] Swap-AB CuTe DSL decode attention for small TP2/TP4 steps

- Link: https://github.com/vllm-project/vllm/pull/62633
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `benchmarks/kernels/benchmark_dsv41_mega_attn.py`, `tests/models/deepseek_v41/nvidia/test_swapab_decode.py`, `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py`, `vllm/models/deepseek_v41/nvidia/ops/swapab_decode_attn.py`; associated commits `4b01cbad1bb6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +2030/-21, 2193 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/ops/swapab_decode_attn.py` added +1263/-0 (1263 lines); hunks: -0,0 +1,1263; symbols: _asm, _v, _fields, _ldg_s32, touching `_asm, _v, _fields`; `tests/models/deepseek_v41/nvidia/test_swapab_decode.py` added +606/-0 (606 lines); hunks: -0,0 +1,606; symbols: Case, cos_sin_cache, _swapab_module, swapab_kernel, touching `Case, cos_sin_cache, _swapab_module`; `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` modified +105/-6 (111 lines); hunks: -13,6 +13,9; -21,6 +24,7; symbols: is_flashmla_mega_attn_supported, _swapab_decode_supported, alloc_mega_attn_output, __init__, touching `is_flashmla_mega_attn_supported, _swapab_decode_supported, alloc_mega_attn_output`; `benchmarks/kernels/benchmark_dsv41_mega_attn.py` modified +48/-12 (60 lines); hunks: -10,17 +10,21; -45,6 +49,10; symbols: bench_decode, mega, padded_q, touching `bench_decode, mega, padded_q`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/ops/swapab_decode_attn.py` added +1263/-0 (1263 lines); hunks: -0,0 +1,1263; symbols: _asm, _v, _fields, _ldg_s32
  - `tests/models/deepseek_v41/nvidia/test_swapab_decode.py` added +606/-0 (606 lines); hunks: -0,0 +1,606; symbols: Case, cos_sin_cache, _swapab_module, swapab_kernel
  - `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` modified +105/-6 (111 lines); hunks: -13,6 +13,9; -21,6 +24,7; symbols: is_flashmla_mega_attn_supported, _swapab_decode_supported, alloc_mega_attn_output, __init__
  - `benchmarks/kernels/benchmark_dsv41_mega_attn.py` modified +48/-12 (60 lines); hunks: -10,17 +10,21; -45,6 +49,10; symbols: bench_decode, mega, padded_q
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/ops/swapab_decode_attn.py
@@ -0,0 +1,1263 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# Adapted from SGLang's swap-AB DSv4 decode attention (Apache-2.0):
+# https://github.com/sgl-project/sglang/blob/91b3692a4c39453694f53ff54b67186ca4a7f34c/python/sglang/kernels/ops/attention/dsv4/decode_attention_sm100.py
+# https://github.com/sgl-project/sglang/blob/91b3692a4c39453694f53ff54b67186ca4a7f34c/python/sglang/kernels/ops/attention/dsv4/decode_attention_sm100_gluon.py
+"""Swap-AB decode attention for DeepSeek V4.1's small decode steps (SM100).
diff -- tests/models/deepseek_v41/nvidia/test_swapab_decode.py
@@ -0,0 +1,606 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""DeepSeek V4.1 swap-AB decode attention vs FlashMLA's mega kernel.
+The swap-AB kernel keeps the mega kernel's contract: it reads Q in the
+chunk-interleaved, head-padded layout and writes MXFP8 in the o-fused layout
+``wo_a`` reads, for the live heads' groups only. The caches are written by
diff -- vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py
@@ -13,6 +13,9 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/ops/swapab_decode_attn.py` added +1263/-0; `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` modified +105/-6
  - tests: `tests/models/deepseek_v41/nvidia/test_swapab_decode.py` added +606/-0
  - other: `benchmarks/kernels/benchmark_dsv41_mega_attn.py` modified +48/-12
- Risk and verification: The selected diff files include tests in `tests/models/deepseek_v41/nvidia/test_swapab_decode.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #62647 - [Bugfix][Frontend] Materialize DeepSeek V4.1 content iterators before deepcopy

- Link: https://github.com/vllm-project/vllm/pull/62647
- Status/date: merged / 2026-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tokenizers_/test_deepseek_v41.py`, `vllm/tokenizers/deepseek_v41.py`; associated commits `643d6531feef`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +31/-1, 53 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tokenizers_/test_deepseek_v41.py` modified +24/-0 (24 lines); hunks: -175,6 +175,30 @@ def test_raw_text_parts_preserve_reference_separator():; symbols: test_raw_text_parts_preserve_reference_separator, test_request_content_iterator_can_be_rendered_repeatedly, touching `test_raw_text_parts_preserve_reference_separator, test_request_content_iterator_can_be_rendered_repeatedly`; `vllm/tokenizers/deepseek_v41.py` modified +7/-1 (8 lines); hunks: -2,6 +2,7; -30,7 +31,12 @@ def _normalize_messages(; symbols: _normalize_messages, touching `_normalize_messages`.
- Code diff details:
  - `tests/tokenizers_/test_deepseek_v41.py` modified +24/-0 (24 lines); hunks: -175,6 +175,30 @@ def test_raw_text_parts_preserve_reference_separator():; symbols: test_raw_text_parts_preserve_reference_separator, test_request_content_iterator_can_be_rendered_repeatedly
  - `vllm/tokenizers/deepseek_v41.py` modified +7/-1 (8 lines); hunks: -2,6 +2,7; -30,7 +31,12 @@ def _normalize_messages(; symbols: _normalize_messages
- Key code excerpts:

```diff
diff -- tests/tokenizers_/test_deepseek_v41.py
@@ -175,6 +175,30 @@ def test_raw_text_parts_preserve_reference_separator():
+@pytest.mark.parametrize(
+    ("content", "stream"),
+    [
+        ([], False),
+        ([], True),
+        ([{"type": "text", "text": "hello"}], False),
diff -- vllm/tokenizers/deepseek_v41.py
@@ -2,6 +2,7 @@
+from collections.abc import Iterator
@@ -30,7 +31,12 @@ def _normalize_messages(
-    result = [dict(message) for message in copy.deepcopy(messages)]
+    result: list[dict[str, Any]] = []
+    for original_message in messages:
+        content = original_message.get("content")
```

- Extracted files (not manually reviewed):
  - tests: `tests/tokenizers_/test_deepseek_v41.py` modified +24/-0
  - runtime: `vllm/tokenizers/deepseek_v41.py` modified +7/-1
- Risk and verification: The selected diff files include tests in `tests/tokenizers_/test_deepseek_v41.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #62729 - [Bugfix] Honor add_generation_prompt and continue_final_message in the DeepSeek V4.1 tokenizer

- Link: https://github.com/vllm-project/vllm/pull/62729
- Status/date: merged / 2026-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/parser/engine/test_deepseek_v41.py`, `tests/tokenizers_/test_deepseek_v41.py`, `vllm/parser/deepseek_v41.py`, `vllm/tokenizers/deepseek_v41.py`, `vllm/tokenizers/deepseek_v41_encoding.py`; associated commits `925db4c416b8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +197/-6, 313 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tokenizers_/test_deepseek_v41.py` modified +110/-2 (112 lines); hunks: -48,21 +48,31 @@ def test_reference_encoder_fixtures(case_id):; -403,3 +413,101 @@ def test_dropped_developer_only_image_leaves_text_prompt(r...; symbols: test_reference_encoder_fixtures, test_dropped_developer_only_image_leaves_text_prompt, test_generation_prompt_only_controls_final_turn, test_continue_final_message_preserves_historical_eos, touching `test_reference_encoder_fixtures, test_dropped_developer_only_image_leaves_text_prompt, test_generation_prompt_only_controls_final_turn`; `vllm/tokenizers/deepseek_v41_encoding.py` modified +32/-3 (35 lines); hunks: -332,6 +332,8 @@ def render_message(; -350,7 +352,8 @@ def render_message(; symbols: render_message, touching `render_message`; `vllm/tokenizers/deepseek_v41.py` modified +2/-0 (2 lines); hunks: -127,6 +127,8 @@ def apply_chat_template(; symbols: apply_chat_template, touching `apply_chat_template`; `tests/parser/engine/test_deepseek_v41.py` modified +49/-1 (50 lines); hunks: -27,7 +27,7; -132,6 +132,54 @@ def test_reasoning_adapter_controls_and_usage(; symbols: tokenizer_for, test_reasoning_adapter_controls_and_usage, test_prompt_closed_reasoning_is_scoped_to_current_turn, test_python_argument_conversion_and_partial_values, touching `tokenizer_for, test_reasoning_adapter_controls_and_usage, test_prompt_closed_reasoning_is_scoped_to_current_turn`.
- Code diff details:
  - `tests/tokenizers_/test_deepseek_v41.py` modified +110/-2 (112 lines); hunks: -48,21 +48,31 @@ def test_reference_encoder_fixtures(case_id):; -403,3 +413,101 @@ def test_dropped_developer_only_image_leaves_text_prompt(r...; symbols: test_reference_encoder_fixtures, test_dropped_developer_only_image_leaves_text_prompt, test_generation_prompt_only_controls_final_turn, test_continue_final_message_preserves_historical_eos
  - `vllm/tokenizers/deepseek_v41_encoding.py` modified +32/-3 (35 lines); hunks: -332,6 +332,8 @@ def render_message(; -350,7 +352,8 @@ def render_message(; symbols: render_message
  - `vllm/tokenizers/deepseek_v41.py` modified +2/-0 (2 lines); hunks: -127,6 +127,8 @@ def apply_chat_template(; symbols: apply_chat_template
  - `tests/parser/engine/test_deepseek_v41.py` modified +49/-1 (50 lines); hunks: -27,7 +27,7; -132,6 +132,54 @@ def test_reasoning_adapter_controls_and_usage(; symbols: tokenizer_for, test_reasoning_adapter_controls_and_usage, test_prompt_closed_reasoning_is_scoped_to_current_turn, test_python_argument_conversion_and_partial_values
  - `vllm/parser/deepseek_v41.py` modified +4/-0 (4 lines); hunks: -20,6 +20,9; -38,6 +41,7 @@ def deepseek_v41_config(thinking: bool = False) -> ParserEngin...; symbols: deepseek_v41_config
- Key code excerpts:

```diff
diff -- tests/tokenizers_/test_deepseek_v41.py
@@ -48,21 +48,31 @@ def test_reference_encoder_fixtures(case_id):
+    # The reference encodes a conversation that ends with an assistant message as
+    # closed history, which is add_generation_prompt=False here.
+    final_assistant = messages[-1]["role"] == "assistant"
+            add_generation_prompt=not final_assistant,
-        prompt = render(
-            messages,
diff -- vllm/tokenizers/deepseek_v41_encoding.py
@@ -332,6 +332,8 @@ def render_message(
+    add_generation_prompt: bool = True,
+    continue_final_message: bool = False,
@@ -350,7 +352,8 @@ def render_message(
-    wo_eos = msg.get("wo_eos", False)
+    is_last = index == len(messages) - 1
+    wo_eos = msg.get("wo_eos", False) or (is_last and continue_final_message)
diff -- vllm/tokenizers/deepseek_v41.py
@@ -127,6 +127,8 @@ def apply_chat_template(
```

- Extracted files (not manually reviewed):
  - tests: `tests/tokenizers_/test_deepseek_v41.py` modified +110/-2; `tests/parser/engine/test_deepseek_v41.py` modified +49/-1
  - runtime: `vllm/tokenizers/deepseek_v41_encoding.py` modified +32/-3; `vllm/tokenizers/deepseek_v41.py` modified +2/-0; `vllm/parser/deepseek_v41.py` modified +4/-0
- Risk and verification: The selected diff files include tests in `tests/tokenizers_/test_deepseek_v41.py`, `tests/parser/engine/test_deepseek_v41.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #63921 - [Perf][DSv4.1] Extend the latency_specialized decode on NVIDIA

- Link: https://github.com/vllm-project/vllm/pull/63921
- Status/date: merged / 2026-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/deepseek_v41/nvidia/specialized_decode/test_all_gather.py`, `tests/models/deepseek_v41/nvidia/specialized_decode/test_decode_topk.py`, `tests/models/deepseek_v41/nvidia/specialized_decode/test_kernels.py`, `tests/models/deepseek_v41/nvidia/specialized_decode/test_layers.py`, `tests/models/deepseek_v41/nvidia/specialized_decode/test_numerics.py` and 38 files; associated commits `c58e7f6d0531`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 41 files, +6655/-790, 9732 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/specialized_decode/attention/decode_topk_cute.py` added +1331/-0 (1331 lines); hunks: -0,0 +1,1331; symbols: _asm, _v, _u32x4, load_u32x4, touching `_asm, _v, _u32x4`; `vllm/models/deepseek_v41/nvidia/specialized_decode/attention/sparse_mla_cute.py` added +986/-0 (986 lines); hunks: -0,0 +1,986; symbols: _sdesc, _asm, _v, cp_async_16, touching `_sdesc, _asm, _v`; `vllm/models/deepseek_v41/nvidia/ops/cute_dsl/all_reduce_mhc.py` modified +582/-124 (706 lines); hunks: -1,7 +1,29; -13,6 +35,22; symbols: _SharedOnlyPublishDeviceKernel, __init__, kernel, touching `_SharedOnlyPublishDeviceKernel, __init__, kernel`; `vllm/models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_gemm_cute.py` modified +429/-126 (555 lines); hunks: -40,7 +40,7; -62,22 +62,36; symbols: RoutedExpertGemm, _launch, kernel, SharedStorage, touching `RoutedExpertGemm, _launch, kernel`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/specialized_decode/attention/decode_topk_cute.py` added +1331/-0 (1331 lines); hunks: -0,0 +1,1331; symbols: _asm, _v, _u32x4, load_u32x4
  - `vllm/models/deepseek_v41/nvidia/specialized_decode/attention/sparse_mla_cute.py` added +986/-0 (986 lines); hunks: -0,0 +1,986; symbols: _sdesc, _asm, _v, cp_async_16
  - `vllm/models/deepseek_v41/nvidia/ops/cute_dsl/all_reduce_mhc.py` modified +582/-124 (706 lines); hunks: -1,7 +1,29; -13,6 +35,22; symbols: _SharedOnlyPublishDeviceKernel, __init__, kernel
  - `vllm/models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_gemm_cute.py` modified +429/-126 (555 lines); hunks: -40,7 +40,7; -62,22 +62,36; symbols: RoutedExpertGemm, _launch, kernel, SharedStorage
  - `vllm/models/deepseek_v41/nvidia/ops/cute_dsl/all_gather.py` added +405/-0 (405 lines); hunks: -0,0 +1,405; symbols: _asm, _load_u32x4, _store_u32x4, _load_volatile_u32
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/specialized_decode/attention/decode_topk_cute.py
@@ -0,0 +1,1331 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Decode top-k of the dense indexers straight from their BF16 logits, in CuTe DSL.
+The problem. In a decode step each dense indexer layer scores every compressed
+token of a row (SM100's paged MQA logits are BF16) and keeps the ``k`` largest:
+the token top-512, and in the candidate source also the top-2048 of the rows'
diff -- vllm/models/deepseek_v41/nvidia/specialized_decode/attention/sparse_mla_cute.py
@@ -0,0 +1,986 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""The sparse-MLA decode of small batches, in CuTe DSL.
+The problem. In a decode step every query token (DeepSeek-V4's MLA after the
+query projection: 16 heads a rank at TP4, FP8 E4M3, head dim 512) attends to
+its own sparse set of KV rows. A row is 512 FP8 bytes and serves as both K and
diff -- vllm/models/deepseek_v41/nvidia/ops/cute_dsl/all_reduce_mhc.py
@@ -1,7 +1,29 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/specialized_decode/attention/decode_topk_cute.py` added +1331/-0; `vllm/models/deepseek_v41/nvidia/specialized_decode/attention/sparse_mla_cute.py` added +986/-0; `vllm/models/deepseek_v41/nvidia/ops/cute_dsl/all_reduce_mhc.py` modified +582/-124; `vllm/models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_gemm_cute.py` modified +429/-126; `vllm/models/deepseek_v41/nvidia/ops/cute_dsl/all_gather.py` added +405/-0; `vllm/models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_route_cute.py` modified +265/-69
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/nvidia/specialized_decode/attention/decode_topk_cute.py`, `vllm/models/deepseek_v41/nvidia/specialized_decode/attention/sparse_mla_cute.py`, `vllm/models/deepseek_v41/nvidia/ops/cute_dsl/all_reduce_mhc.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #59802 - [ROCm][DSv4.1][Perf] Overlap the mHC gate projection with attention and FFN

- Link: https://github.com/vllm-project/vllm/pull/59802
- Status/date: merged / 2026-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/amd/mhc.py`, `vllm/models/deepseek_v41/amd/model.py`; associated commits `7871c62b61ac`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +592/-6, 741 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/mhc.py` added +140/-0 (140 lines); hunks: -0,0 +1,140; symbols: supports_mhc_overlap, MHCOverlapStream, __init__, fork, touching `supports_mhc_overlap, MHCOverlapStream, __init__`; `vllm/models/deepseek_v41/amd/model.py` modified +44/-6 (50 lines); hunks: -2,6 +2,7; -15,8 +16,13; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/mhc.py` added +140/-0 (140 lines); hunks: -0,0 +1,140; symbols: supports_mhc_overlap, MHCOverlapStream, __init__, fork
  - `vllm/models/deepseek_v41/amd/model.py` modified +44/-6 (50 lines); hunks: -2,6 +2,7; -15,8 +16,13; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/mhc.py
@@ -0,0 +1,140 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Overlap the DSV4.1 mHC gate projection with the next sublayer on ROCm."""
+import torch
+from vllm.config import VllmConfig
+from vllm.model_executor.kernels.mhc.triton import mhc_post_collapse_rms_norm_triton
diff -- vllm/models/deepseek_v41/amd/model.py
@@ -2,6 +2,7 @@
+from functools import partial
@@ -15,8 +16,13 @@
-from vllm.forward_context import get_forward_context, is_forward_context_available
+from vllm.forward_context import (
+    get_forward_context,
+    in_piecewise_cudagraph,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/mhc.py` added +140/-0; `vllm/models/deepseek_v41/amd/model.py` modified +44/-6
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/amd/mhc.py`, `vllm/models/deepseek_v41/amd/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #63367 - [ROCm][DSv4.1] Shard the Engram gate so TP ranks gather only the value slice

- Link: https://github.com/vllm-project/vllm/pull/63367
- Status/date: merged / 2026-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/amd/engram.py`, `vllm/models/deepseek_v41/amd/model.py`, `vllm/models/deepseek_v41/common/engram.py`; associated commits `586d2f7324bf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +504/-12, 576 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/engram.py` added +281/-0 (281 lines); hunks: -0,0 +1,281; symbols: _shards_engram_gate, _engram_gate_partials_kernel, _engram_gate_finish_kernel, RocmEngram, touching `_shards_engram_gate, _engram_gate_partials_kernel, _engram_gate_finish_kernel`; `vllm/models/deepseek_v41/common/engram.py` modified +28/-11 (39 lines); hunks: -1701,17 +1701,8 @@ def __init__(; -1725,6 +1716,22 @@ def __init__(; symbols: __init__, _create_wkv, _create_embedding, forward, touching `__init__, _create_wkv, _create_embedding`; `vllm/models/deepseek_v41/amd/model.py` modified +2/-1 (3 lines); hunks: -65,6 +65,7; -212,7 +213,7 @@ def __init__(; symbols: __init__, touching `__init__`; `tests/kernels/test_engram.py` modified +193/-0 (193 lines); hunks: -7,16 +7,22; -144,6 +150,193 @@ def check_local_projection(_, args):; symbols: _reference_engram_post_wkv, check_local_projection, test_sharded_engram_post_wkv_matches_reference, record, touching `_reference_engram_post_wkv, check_local_projection, test_sharded_engram_post_wkv_matches_reference`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/engram.py` added +281/-0 (281 lines); hunks: -0,0 +1,281; symbols: _shards_engram_gate, _engram_gate_partials_kernel, _engram_gate_finish_kernel, RocmEngram
  - `vllm/models/deepseek_v41/common/engram.py` modified +28/-11 (39 lines); hunks: -1701,17 +1701,8 @@ def __init__(; -1725,6 +1716,22 @@ def __init__(; symbols: __init__, _create_wkv, _create_embedding, forward
  - `vllm/models/deepseek_v41/amd/model.py` modified +2/-1 (3 lines); hunks: -65,6 +65,7; -212,7 +213,7 @@ def __init__(; symbols: __init__
  - `tests/kernels/test_engram.py` modified +193/-0 (193 lines); hunks: -7,16 +7,22; -144,6 +150,193 @@ def check_local_projection(_, args):; symbols: _reference_engram_post_wkv, check_local_projection, test_sharded_engram_post_wkv_matches_reference, record
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/engram.py
@@ -0,0 +1,281 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Engram with a TP-sharded gate on gfx942 and gfx950."""
+import torch
+from vllm.distributed import (
+    get_tensor_model_parallel_rank,
diff -- vllm/models/deepseek_v41/common/engram.py
@@ -1701,17 +1701,8 @@ def __init__(
-        # Without sequence parallelism every TP rank holds every token, so
-        # shard the output columns instead of replicating the projection.
-        self.wkv = ColumnParallelLinear(
-            n_hash_cols * layout.head_dim,
-            self.dim * (self.hc_mult + 1),
-            bias=False,
diff -- vllm/models/deepseek_v41/amd/model.py
@@ -65,6 +65,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/engram.py` added +281/-0; `vllm/models/deepseek_v41/common/engram.py` modified +28/-11; `vllm/models/deepseek_v41/amd/model.py` modified +2/-1
  - tests: `tests/kernels/test_engram.py` modified +193/-0
- Risk and verification: The selected diff files include tests in `tests/kernels/test_engram.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65552 - [CI][DSv4.1] Give the MXFP8 linear test stub a params_dtype

- Link: https://github.com/vllm-project/vllm/pull/65552
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/deepseek_v41/nvidia/specialized_decode/test_kernels.py`; associated commits `19e3cfb4f8bf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-0, 8 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/deepseek_v41/nvidia/specialized_decode/test_kernels.py` modified +1/-0 (1 lines); hunks: -495,6 +495,7 @@ class _Mxfp8Linear(nn.Module):; symbols: _Mxfp8Linear, __init__, touching `_Mxfp8Linear, __init__`.
- Code diff details:
  - `tests/models/deepseek_v41/nvidia/specialized_decode/test_kernels.py` modified +1/-0 (1 lines); hunks: -495,6 +495,7 @@ class _Mxfp8Linear(nn.Module):; symbols: _Mxfp8Linear, __init__
- Key code excerpts:

```diff
diff -- tests/models/deepseek_v41/nvidia/specialized_decode/test_kernels.py
@@ -495,6 +495,7 @@ class _Mxfp8Linear(nn.Module):
+        self.params_dtype = torch.bfloat16
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/deepseek_v41/nvidia/specialized_decode/test_kernels.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/models/deepseek_v41/nvidia/specialized_decode/test_kernels.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #60762 - [Bugfix][DSv4.1] Declare 64-token kernel blocks for SM120 sparse backends

- Link: https://github.com/vllm-project/vllm/pull/60762
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py`; associated commits `7ecc83a98775`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +9/-0, 30 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` modified +5/-0 (5 lines); hunks: -31,6 +31,7; -63,6 +64,10 @@ class DeepseekV4FlashInferMLASparseBackend(DeepseekV4SparseML...; symbols: DeepseekV4FlashInferMLASparseBackend, get_supported_kernel_block_sizes, touching `DeepseekV4FlashInferMLASparseBackend, get_supported_kernel_block_sizes`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` modified +5/-0 (5 lines); hunks: -31,6 +31,7; -63,6 +64,10 @@ class DeepseekV4FlashInferMLASparseBackend(DeepseekV4SparseML...; symbols: DeepseekV4FlashInferMLASparseBackend, get_supported_kernel_block_sizes
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py
@@ -31,6 +31,7 @@
+from vllm.platforms import current_platform
@@ -63,6 +64,10 @@ class DeepseekV4FlashInferMLASparseBackend(DeepseekV4SparseMLABackend):
+        # SM12x kernels only instantiate 64-token sparse-MLA blocks (128
+        # trips the block_kv assert, #59203).
+        if current_platform.is_device_capability_family(120):
+            return [64]
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` modified +5/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #63027 - [ROCm][Perf][DSv4.1] Mono: tuned K1/K2 for the TP2 compress-ratio-2 layers on MI355X

- Link: https://github.com/vllm-project/vllm/pull/63027
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_dsv41_mono_numerics.py`, `vllm/models/deepseek_v41/amd/mono/README.md`, `vllm/models/deepseek_v41/amd/mono/attention/back.py`, `vllm/models/deepseek_v41/amd/mono/attention/front.py`, `vllm/models/deepseek_v41/amd/mono/attention/plan.py` and 12 files; associated commits `c6ae8d68f294`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +1248/-203, 2530 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +542/-79 (621 lines); hunks: -65,8 +65,12; -90,6 +94,7; symbols: scratch_layout, put_mxfp8_group_vllm, router_task_weights, stage_router, touching `scratch_layout, put_mxfp8_group_vllm, router_task_weights`; `vllm/models/deepseek_v41/amd/mono/stages/seam.py` modified +196/-6 (202 lines); hunks: -33,6 +33,8; -50,6 +52,7; symbols: slice_mix, stage_reduce_slice, reduce_slice_quad, slice_rest, touching `slice_mix, stage_reduce_slice, reduce_slice_quad`; `vllm/models/deepseek_v41/amd/mono/layer.py` modified +133/-40 (173 lines); hunks: -34,10 +34,19; -89,6 +98,24 @@ class MonoBuild:; symbols: MonoBuild, tuned, _moe_key, _ffn_symbol_params, touching `MonoBuild, tuned, _moe_key`; `vllm/models/deepseek_v41/amd/mono/attention/front.py` modified +92/-27 (119 lines); hunks: -64,6 +64,7; -82,7 +83,10; symbols: FrontBuild, plus, publish, quant_x_half, touching `FrontBuild, plus, publish`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +542/-79 (621 lines); hunks: -65,8 +65,12; -90,6 +94,7; symbols: scratch_layout, put_mxfp8_group_vllm, router_task_weights, stage_router
  - `vllm/models/deepseek_v41/amd/mono/stages/seam.py` modified +196/-6 (202 lines); hunks: -33,6 +33,8; -50,6 +52,7; symbols: slice_mix, stage_reduce_slice, reduce_slice_quad, slice_rest
  - `vllm/models/deepseek_v41/amd/mono/layer.py` modified +133/-40 (173 lines); hunks: -34,10 +34,19; -89,6 +98,24 @@ class MonoBuild:; symbols: MonoBuild, tuned, _moe_key, _ffn_symbol_params
  - `vllm/models/deepseek_v41/amd/mono/attention/front.py` modified +92/-27 (119 lines); hunks: -64,6 +64,7; -82,7 +83,10; symbols: FrontBuild, plus, publish, quant_x_half
  - `vllm/models/deepseek_v41/amd/mono/attention/back.py` modified +86/-16 (102 lines); hunks: -67,6 +67,7; -77,9 +78,13; symbols: BackBuild, plus, p_row, publish
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/mono/stages/moe.py
@@ -65,8 +65,12 @@
+    oob,
+    oob_rsrc,
+    udiv,
+    umod,
@@ -90,6 +94,7 @@
+    uniform,
diff -- vllm/models/deepseek_v41/amd/mono/stages/seam.py
@@ -33,6 +33,8 @@
+    bf2_f32,
+    bf16_pair,
@@ -50,6 +52,7 @@
+    ld_vec,
@@ -246,6 +249,171 @@ def slice_mix(c, task, t0, n):
+# ---------------------------------------------------------------- reduce + slice
diff -- vllm/models/deepseek_v41/amd/mono/layer.py
@@ -34,10 +34,19 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +542/-79; `vllm/models/deepseek_v41/amd/mono/stages/seam.py` modified +196/-6; `vllm/models/deepseek_v41/amd/mono/layer.py` modified +133/-40; `vllm/models/deepseek_v41/amd/mono/attention/front.py` modified +92/-27; `vllm/models/deepseek_v41/amd/mono/attention/back.py` modified +86/-16; `vllm/models/deepseek_v41/amd/mono/common/mx.py` modified +43/-8
  - tests: `tests/models/test_dsv41_mono_numerics.py` modified +62/-9
- Risk and verification: The selected diff files include tests in `tests/models/test_dsv41_mono_numerics.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #63891 - [ROCm][Perf][DSv4.1] Run DSpark's fused Markov sampling on gfx950 with --monokernel

- Link: https://github.com/vllm-project/vllm/pull/63891
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `tests/kernels/models/amd/test_dsv41_gfx942_fused_markov.py`, `tests/models/test_dsv41_mono_decode.py`, `vllm/models/deepseek_v41/amd/ops/__init__.py`, `vllm/models/deepseek_v41/amd/ops/fused_markov.py`, `vllm/models/deepseek_v41/amd/ops/swa_decode_meta.py`; associated commits `49c1a73a2ee9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +91/-28, 227 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_dsv41_mono_decode.py` modified +69/-12 (81 lines); hunks: -811,21 +811,78 @@ def sample_sequential(s, n, h):; symbols: sample_sequential, test_dspark_draft_model_samples_with_fused_markov, _Kernel, touching `sample_sequential, test_dspark_draft_model_samples_with_fused_markov, _Kernel`; `vllm/models/deepseek_v41/amd/ops/fused_markov.py` modified +11/-6 (17 lines); hunks: -25,16 +25,16; -50,6 +50,8; symbols: _why_not, sample_sequential, touching `_why_not, sample_sequential`; `vllm/models/deepseek_v41/amd/ops/__init__.py` modified +7/-7 (14 lines); hunks: -1,7 +1,7; -10,7 +10,8; symbols: record_monokernel, enabled, swa_decode_meta_enabled, monokernel_cdna3_or_4, touching `record_monokernel, enabled, swa_decode_meta_enabled`; `vllm/models/deepseek_v41/amd/ops/swa_decode_meta.py` modified +3/-3 (6 lines); hunks: -23,7 +23,7; -32,7 +32,7; symbols: build, touching `build`.
- Code diff details:
  - `tests/models/test_dsv41_mono_decode.py` modified +69/-12 (81 lines); hunks: -811,21 +811,78 @@ def sample_sequential(s, n, h):; symbols: sample_sequential, test_dspark_draft_model_samples_with_fused_markov, _Kernel
  - `vllm/models/deepseek_v41/amd/ops/fused_markov.py` modified +11/-6 (17 lines); hunks: -25,16 +25,16; -50,6 +50,8; symbols: _why_not, sample_sequential
  - `vllm/models/deepseek_v41/amd/ops/__init__.py` modified +7/-7 (14 lines); hunks: -1,7 +1,7; -10,7 +10,8; symbols: record_monokernel, enabled, swa_decode_meta_enabled, monokernel_cdna3_or_4
  - `vllm/models/deepseek_v41/amd/ops/swa_decode_meta.py` modified +3/-3 (6 lines); hunks: -23,7 +23,7; -32,7 +32,7; symbols: build
  - `tests/kernels/models/amd/test_dsv41_gfx942_fused_markov.py` modified +1/-0 (1 lines); hunks: -39,6 +39,7 @@ def _set_gate(monkeypatch, on: bool):; symbols: _set_gate, _MarkovW2
- Key code excerpts:

```diff
diff -- tests/models/test_dsv41_mono_decode.py
@@ -811,21 +811,78 @@ def sample_sequential(s, n, h):
-@pytest.mark.parametrize("taken", [True, False])
-def test_dspark_draft_model_samples_with_fused_markov(monkeypatch, taken):
+@pytest.mark.parametrize(
+    "cdna, monokernel, rows, taken",
+    [
+        (4, True, 5, True),
diff -- vllm/models/deepseek_v41/amd/ops/fused_markov.py
@@ -25,16 +25,16 @@
-It runs on gfx942 with --monokernel (``ops.enabled()``). The speculator asks
-the draft model's ``sample_sequential`` (dspark.py) before its loop, and that
-calls ``sample_sequential`` here.
+It runs on gfx942 and gfx950 with --monokernel (``ops.monokernel_cdna3_or_4()``).
+The speculator asks the draft model's ``sample_sequential`` (dspark.py)
+before its loop, and that calls ``sample_sequential`` here.
diff -- vllm/models/deepseek_v41/amd/ops/__init__.py
@@ -1,7 +1,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_dsv41_mono_decode.py` modified +69/-12; `tests/kernels/models/amd/test_dsv41_gfx942_fused_markov.py` modified +1/-0
  - runtime: `vllm/models/deepseek_v41/amd/ops/fused_markov.py` modified +11/-6; `vllm/models/deepseek_v41/amd/ops/__init__.py` modified +7/-7; `vllm/models/deepseek_v41/amd/ops/swa_decode_meta.py` modified +3/-3
- Risk and verification: The selected diff files include tests in `tests/models/test_dsv41_mono_decode.py`, `tests/kernels/models/amd/test_dsv41_gfx942_fused_markov.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65986 - [Recipes] Update DeepSeek-V4.1-Flash AgentX presets for GB200 and B200

- Link: https://github.com/vllm-project/vllm/pull/65986
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; associated commits `86fdabec0c82`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +359/-172, 668 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +359/-172 (531 lines); hunks: -5,7 +5,7 @@ meta:; -328,6 +328,7 @@ strategy_overrides:.
- Code diff details:
  - `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +359/-172 (531 lines); hunks: -5,7 +5,7 @@ meta:; -328,6 +328,7 @@ strategy_overrides:
- Key code excerpts:

```diff
diff -- recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml
@@ -5,7 +5,7 @@ meta:
-  date_updated: 2026-10-25
+  date_updated: 2026-11-05
@@ -328,6 +328,7 @@ strategy_overrides:
+      # The InferenceX AgentX settings on top are the gb200_agentx_tp preset.
@@ -406,17 +407,19 @@ presets:
-    description: "TP4 for concurrency 1 to 128 and TP2 at concurrency 1, with THP-backed Engram tables, FlashInfer autotuning, 0.97 GPU memory and graph sizes in DSpark verificati
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +359/-172
- Risk and verification: The matched documentation or recipe is in `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #65249 - [ROCm][DSv4.1] Enable prefix-cache SWA replay on gfx942

- Link: https://github.com/vllm-project/vllm/pull/65249
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `tests/v1/attention/test_deepseek_v4_swa_visible.py`, `vllm/models/deepseek_v41/amd/model.py`, `vllm/models/deepseek_v41/attention.py`; associated commits `6f74a43da17c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +16/-14, 65 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/attention.py` modified +8/-9 (17 lines); hunks: -612,19 +612,18 @@ def __init__(; symbols: __init__, touching `__init__`; `vllm/models/deepseek_v41/amd/model.py` modified +2/-2 (4 lines); hunks: -615,8 +615,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, touching `__init__`; `tests/v1/attention/test_deepseek_v4_swa_visible.py` modified +6/-3 (9 lines); hunks: -927,19 +927,22 @@ def _o_proj(self, attn_out: torch.Tensor, positions: torch...; symbols: _o_proj, test_prefix_cache_replays_the_swa_window, touching `_o_proj, test_prefix_cache_replays_the_swa_window`.
- Code diff details:
  - `vllm/models/deepseek_v41/attention.py` modified +8/-9 (17 lines); hunks: -612,19 +612,18 @@ def __init__(; symbols: __init__
  - `vllm/models/deepseek_v41/amd/model.py` modified +2/-2 (4 lines); hunks: -615,8 +615,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
  - `tests/v1/attention/test_deepseek_v4_swa_visible.py` modified +6/-3 (9 lines); hunks: -927,19 +927,22 @@ def _o_proj(self, attn_out: torch.Tensor, positions: torch...; symbols: _o_proj, test_prefix_cache_replays_the_swa_window
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/attention.py
@@ -612,19 +612,18 @@ def __init__(
-        # CDNA4 (MI350/MI355, gfx950) is where prefix-cache SWA replay is
-        # validated. The AITER sparse-MLA path and the default Triton gather
-        # path both clamp to replay_start. CDNA3 and other ROCm archs have
-        # not been validated, so the sliding-window cache stays in the prefix
-        # cache there. The CDNA version is imported only on ROCm: loading the
-        # ROCm platform resolves the GPU arch and fails when no GPU is visible.
diff -- vllm/models/deepseek_v41/amd/model.py
@@ -615,8 +615,8 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        # swa_cache_layer.bounded_replay off only when the CDNA version is
-        # not 4. CDNA4 keeps the window in bounded replay.
+        # swa_cache_layer.bounded_replay off unless the CDNA version
+        # is compatible.
diff -- tests/v1/attention/test_deepseek_v4_swa_visible.py
@@ -927,19 +927,22 @@ def _o_proj(self, attn_out: torch.Tensor, positions: torch.Tensor):
-        (True, 3, True, False),
+        (True, 3, True, True),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/attention.py` modified +8/-9; `vllm/models/deepseek_v41/amd/model.py` modified +2/-2
  - tests: `tests/v1/attention/test_deepseek_v4_swa_visible.py` modified +6/-3
- Risk and verification: The selected diff files include tests in `tests/v1/attention/test_deepseek_v4_swa_visible.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #62517 - [Bugfix][Parser] DeepSeek V4.1: don't leak a ` ` opener into content

- Link: https://github.com/vllm-project/vllm/pull/62517
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `tests/parser/engine/test_deepseek_v41.py`, `vllm/parser/deepseek_v41.py`; associated commits `0f0172d90329`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +62/-1, 91 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/parser/engine/test_deepseek_v41.py` modified +53/-0 (53 lines); hunks: -25,6 +25,9; -96,6 +99,56 @@ def test_registered_adapters_parse_complete_output(thinking):; symbols: tokenizer_for, test_registered_adapters_parse_complete_output, test_v4_wrapper_name_opens_tool_block, test_v4_wrapper_name_ends_reasoning, touching `tokenizer_for, test_registered_adapters_parse_complete_output, test_v4_wrapper_name_opens_tool_block`; `vllm/parser/deepseek_v41.py` modified +9/-1 (10 lines); hunks: -15,6 +15,8; -42,7 +44,13 @@ def deepseek_v41_config(thinking: bool = False) -> ParserEngi...; symbols: deepseek_v41_config, touching `deepseek_v41_config`.
- Code diff details:
  - `tests/parser/engine/test_deepseek_v41.py` modified +53/-0 (53 lines); hunks: -25,6 +25,9; -96,6 +99,56 @@ def test_registered_adapters_parse_complete_output(thinking):; symbols: tokenizer_for, test_registered_adapters_parse_complete_output, test_v4_wrapper_name_opens_tool_block, test_v4_wrapper_name_ends_reasoning
  - `vllm/parser/deepseek_v41.py` modified +9/-1 (10 lines); hunks: -15,6 +15,8; -42,7 +44,13 @@ def deepseek_v41_config(thinking: bool = False) -> ParserEngi...; symbols: deepseek_v41_config
- Key code excerpts:

```diff
diff -- tests/parser/engine/test_deepseek_v41.py
@@ -25,6 +25,9 @@
+# V4's ``tool_calls`` wrapper name with V4.1's spacing (#62051).
+V4_NAMED_CALLS = CALLS.replace("｜DSML｜ calls>", "｜DSML｜ tool_calls>")
@@ -96,6 +99,56 @@ def test_registered_adapters_parse_complete_output(thinking):
+@pytest.mark.parametrize("thinking", [False, True])
+@pytest.mark.parametrize("chunk_size", [1, 7, 10000])
+def test_v4_wrapper_name_opens_tool_block(thinking, chunk_size):
diff -- vllm/parser/deepseek_v41.py
@@ -15,6 +15,8 @@
+# V4's ``tool_calls`` wrapper name with V4.1's spacing (#62051).
+DSML_TOOL_START_VARIANTS: tuple[str, ...] = ("<｜DSML｜ tool_calls>",)
@@ -42,7 +44,13 @@ def deepseek_v41_config(thinking: bool = False) -> ParserEngineConfig:
-        terminals={**config.terminals, **terminal_overrides},
+        terminals={
+            **config.terminals,
```

- Extracted files (not manually reviewed):
  - tests: `tests/parser/engine/test_deepseek_v41.py` modified +53/-0
  - runtime: `vllm/parser/deepseek_v41.py` modified +9/-1
- Risk and verification: The selected diff files include tests in `tests/parser/engine/test_deepseek_v41.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65524 - [Perf][DSv4.1] Replay one row for far prefill chunks

- Link: https://github.com/vllm-project/vllm/pull/65524
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v41_replay_batch.py`, `vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py`, `vllm/models/deepseek_v41/nvidia/model_state.py`; associated commits `b389f03ff6f6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +156/-31, 356 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/model_state.py` modified +87/-28 (115 lines); hunks: -105,7 +105,7 @@ def _pad_replayed_slots_kernel(; -116,7 +116,6 @@ def _gather_replay_batch_kernel(; symbols: _pad_replayed_slots_kernel, _gather_replay_batch_kernel, get_extra_attn_kwargs, touching `_pad_replayed_slots_kernel, _gather_replay_batch_kernel, get_extra_attn_kwargs`; `tests/models/test_deepseek_v41_replay_batch.py` modified +62/-0 (62 lines); hunks: -65,8 +65,12 @@ def state(monkeypatch, request):; -554,3 +558,61 @@ def test_dp_ranks_pad_to_one_replay_graph(dp_state):; symbols: state, test_dp_ranks_pad_to_one_replay_graph, test_prefill_replays_only_the_prompt_tail, chunk, touching `state, test_dp_ranks_pad_to_one_replay_graph, test_prefill_replays_only_the_prompt_tail`; `vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py` modified +5/-2 (7 lines); hunks: -32,12 +32,15 @@ def __init__(self, vllm_config: VllmConfig, device, layers:...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/model_state.py` modified +87/-28 (115 lines); hunks: -105,7 +105,7 @@ def _pad_replayed_slots_kernel(; -116,7 +116,6 @@ def _gather_replay_batch_kernel(; symbols: _pad_replayed_slots_kernel, _gather_replay_batch_kernel, get_extra_attn_kwargs
  - `tests/models/test_deepseek_v41_replay_batch.py` modified +62/-0 (62 lines); hunks: -65,8 +65,12 @@ def state(monkeypatch, request):; -554,3 +558,61 @@ def test_dp_ranks_pad_to_one_replay_graph(dp_state):; symbols: state, test_dp_ranks_pad_to_one_replay_graph, test_prefill_replays_only_the_prompt_tail, chunk
  - `vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py` modified +5/-2 (7 lines); hunks: -32,12 +32,15 @@ def __init__(self, vllm_config: VllmConfig, device, layers:...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/model_state.py
@@ -105,7 +105,7 @@ def _pad_replayed_slots_kernel(
-    seq_lens_ptr,  # [num_reqs]
+    kv_floor_ptr,  # [num_reqs] lowest replay-layer window KV position to read
@@ -116,7 +116,6 @@ def _gather_replay_batch_kernel(
-    window,
@@ -131,10 +130,7 @@ def _gather_replay_batch_kernel(
-    # A trimmed request holds no replay-layer window KV below its kept rows.
diff -- tests/models/test_deepseek_v41_replay_batch.py
@@ -65,8 +65,12 @@ def state(monkeypatch, request):
+    cfg.model_config.supports_multimodal_inputs = False
+    cfg.scheduler_config.max_num_scheduled_tokens = None
+    cfg.scheduler_config.long_prefill_token_threshold = 0
+    cfg.speculative_config = None
@@ -554,3 +558,61 @@ def test_dp_ranks_pad_to_one_replay_graph(dp_state):
+def test_prefill_replays_only_the_prompt_tail(state):
diff -- vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py
@@ -32,12 +32,15 @@ def __init__(self, vllm_config: VllmConfig, device, layers: DecoderReplayLayers)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/model_state.py` modified +87/-28; `vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py` modified +5/-2
  - tests: `tests/models/test_deepseek_v41_replay_batch.py` modified +62/-0
- Risk and verification: The selected diff files include tests in `tests/models/test_deepseek_v41_replay_batch.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #66397 - [ROCm][Bugfix] Build DSv4.1 replay builders at warmup and the DSv4/DSv4.1 mono runner at load

- Link: https://github.com/vllm-project/vllm/pull/66397
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v41_replay_batch.py`, `vllm/models/deepseek_v4/amd/model.py`, `vllm/models/deepseek_v4/amd/mono_decode.py`, `vllm/models/deepseek_v41/amd/model.py`, `vllm/models/deepseek_v41/amd/mono_decode.py` and 6 files; associated commits `d7710bf0598c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +160/-30, 313 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_dsv4_mono_decode.py` modified +86/-0 (86 lines); hunks: -371,3 +371,89 @@ def test_hca_key_table_is_vllms_c128a_width(monkeypatch):; symbols: test_hca_key_table_is_vllms_c128a_width, _loaded_layer, scale, lin, touching `test_hca_key_table_is_vllms_c128a_width, _loaded_layer, scale`; `vllm/models/deepseek_v41/nvidia/model_state.py` modified +15/-18 (33 lines); hunks: -360,17 +360,9 @@ def prepare_attn(; -591,11 +583,7 @@ def _prepare_replay_batch(; symbols: prepare_attn, _prepare_replay_batch, prepare, _kept_input_batch, touching `prepare_attn, _prepare_replay_batch, prepare`; `vllm/models/deepseek_v4/amd/mono_decode.py` modified +21/-10 (31 lines); hunks: -34,6 +34,7; -63,8 +64,8; symbols: _mono_runner, _select, MonoDecodeLayer, __init__, touching `_mono_runner, _select, MonoDecodeLayer`; `tests/models/test_deepseek_v41_replay_batch.py` modified +25/-1 (26 lines); hunks: -149,6 +149,25 @@ def _prepare(state, batch, cg_mode):; -498,7 +517,12 @@ def launch(*args, **kwargs):; symbols: _prepare, test_replay_builders_built_before_first_trimmed_step, copy_attn_groups, test_replay_batch_keeps_each_request_window, touching `_prepare, test_replay_builders_built_before_first_trimmed_step, copy_attn_groups`.
- Code diff details:
  - `tests/models/test_dsv4_mono_decode.py` modified +86/-0 (86 lines); hunks: -371,3 +371,89 @@ def test_hca_key_table_is_vllms_c128a_width(monkeypatch):; symbols: test_hca_key_table_is_vllms_c128a_width, _loaded_layer, scale, lin
  - `vllm/models/deepseek_v41/nvidia/model_state.py` modified +15/-18 (33 lines); hunks: -360,17 +360,9 @@ def prepare_attn(; -591,11 +583,7 @@ def _prepare_replay_batch(; symbols: prepare_attn, _prepare_replay_batch, prepare, _kept_input_batch
  - `vllm/models/deepseek_v4/amd/mono_decode.py` modified +21/-10 (31 lines); hunks: -34,6 +34,7; -63,8 +64,8; symbols: _mono_runner, _select, MonoDecodeLayer, __init__
  - `tests/models/test_deepseek_v41_replay_batch.py` modified +25/-1 (26 lines); hunks: -149,6 +149,25 @@ def _prepare(state, batch, cg_mode):; -498,7 +517,12 @@ def launch(*args, **kwargs):; symbols: _prepare, test_replay_builders_built_before_first_trimmed_step, copy_attn_groups, test_replay_batch_keeps_each_request_window
  - `vllm/models/deepseek_v41/amd/mono_decode.py` modified +6/-1 (7 lines); hunks: -81,7 +81,7 @@ def _mono_runner(device: torch.device, draft: "MonoDecodeLayer...; -486,6 +486,11 @@ def _create(; symbols: _mono_runner, _create, build_runner, weights
- Key code excerpts:

```diff
diff -- tests/models/test_dsv4_mono_decode.py
@@ -371,3 +371,89 @@ def test_hca_key_table_is_vllms_c128a_width(monkeypatch):
+def _loaded_layer():
+    """A decoder layer as `prepare` reads it, every E8M0 source scale one
+    128 x 128 block."""
+    t = torch.zeros(1)
+    def scale():
+        return torch.ones(1, 1, dtype=torch.uint8)
diff -- vllm/models/deepseek_v41/nvidia/model_state.py
@@ -360,17 +360,9 @@ def prepare_attn(
-        if (
-            self.pcp_size > 1
-            and self.decoder_replay_layers is not None
-            and self._replay_attn_groups is None
-        ):
-            # Initialize replay builders even for untrimmed warmup batches.
diff -- vllm/models/deepseek_v4/amd/mono_decode.py
@@ -34,6 +34,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_dsv4_mono_decode.py` modified +86/-0; `tests/models/test_deepseek_v41_replay_batch.py` modified +25/-1
  - runtime: `vllm/models/deepseek_v41/nvidia/model_state.py` modified +15/-18; `vllm/models/deepseek_v4/amd/mono_decode.py` modified +21/-10; `vllm/models/deepseek_v41/amd/mono_decode.py` modified +6/-1; `vllm/models/deepseek_v41/amd/model.py` modified +4/-0; `vllm/models/deepseek_v4/amd/model.py` modified +3/-0
- Risk and verification: The selected diff files include tests in `tests/models/test_dsv4_mono_decode.py`, `tests/models/test_deepseek_v41_replay_batch.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #64715 - [ROCm][UMBP] Support UMBP standalone mode for DeepSeek-V4.1-Flash

- Link: https://github.com/vllm-project/vllm/pull/64715
- Status/date: merged / 2026-11-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/amd/rocm.py`, `vllm/models/deepseek_v41/attention.py`; associated commits `ee263bc88afc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +433/-28, 806 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/rocm.py` modified +17/-9 (26 lines); hunks: -12,6 +12,9; -72,28 +75,29; symbols: _trust_dsv4_extra_cache_nan_free, _aiter_sparse_mla_enabled, __init__, build, touching `_trust_dsv4_extra_cache_nan_free, _aiter_sparse_mla_enabled, __init__`; `vllm/models/deepseek_v41/attention.py` modified +2/-0 (2 lines); hunks: -1267,6 +1267,7 @@ def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KV...; -1337,6 +1338,7 @@ def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KV...; symbols: get_kv_cache_spec, touching `get_kv_cache_spec`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/rocm.py` modified +17/-9 (26 lines); hunks: -12,6 +12,9; -72,28 +75,29; symbols: _trust_dsv4_extra_cache_nan_free, _aiter_sparse_mla_enabled, __init__, build
  - `vllm/models/deepseek_v41/attention.py` modified +2/-0 (2 lines); hunks: -1267,6 +1267,7 @@ def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KV...; -1337,6 +1338,7 @@ def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KV...; symbols: get_kv_cache_spec
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/rocm.py
@@ -12,6 +12,9 @@
+from vllm.distributed.kv_transfer.kv_connector.utils import (
+    kv_connector_may_load_foreign_kv,
+)
@@ -72,28 +75,29 @@
-    has_kv_transfer: bool,
+    has_foreign_kv_writer: bool,
diff -- vllm/models/deepseek_v41/attention.py
@@ -1267,6 +1267,7 @@ def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec | None:
+            max_tp_shards=1,
@@ -1337,6 +1338,7 @@ def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
+            max_tp_shards=1,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/rocm.py` modified +17/-9; `vllm/models/deepseek_v41/attention.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/amd/rocm.py`, `vllm/models/deepseek_v41/attention.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #66500 - [ROCm][DSv4.1] Look up only local Engram hashes for peer-read tables

- Link: https://github.com/vllm-project/vllm/pull/66500
- Status/date: merged / 2026-11-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/amd/model.py`; associated commits `3bf570ec05cd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +11/-0, 18 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/model.py` modified +11/-0 (11 lines); hunks: -617,6 +617,17 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/model.py` modified +11/-0 (11 lines); hunks: -617,6 +617,17 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/model.py
@@ -617,6 +617,17 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+        engram = next(
+            (
+                layer.engram
+                for layer in islice(self.layers, self.start_layer, self.end_layer)
+                if getattr(layer, "engram", None) is not None
+            ),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/model.py` modified +11/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/amd/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #64001 - [ROCm][DSv4.1] Avoid runtime JIT for offset combine_topk_swa_indices inputs

- Link: https://github.com/vllm-project/vllm/pull/64001
- Status/date: merged / 2026-11-10
- Trace source: `git log --name-only -- <model-files>` found it through `tests/kernels/attention/test_deepseek_v41_combine_topk_swa_warmup.py`, `vllm/models/deepseek_v41/common/ops/cache_utils.py`; associated commits `7691ff6e5b70`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +114/-28, 182 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +12/-28 (40 lines); hunks: -872,26 +872,10 @@ def combine_topk_swa_indices(; -926,9 +910,15 @@ class CompileKey:; symbols: combine_topk_swa_indices, CompileKey, dispatch, compile, touching `combine_topk_swa_indices, CompileKey, dispatch`; `tests/kernels/attention/test_deepseek_v41_combine_topk_swa_warmup.py` added +102/-0 (102 lines); hunks: -0,0 +1,102; symbols: _vllm_config, _record_compiles, hook, _int32, touching `_vllm_config, _record_compiles, hook`.
- Code diff details:
  - `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +12/-28 (40 lines); hunks: -872,26 +872,10 @@ def combine_topk_swa_indices(; -926,9 +910,15 @@ class CompileKey:; symbols: combine_topk_swa_indices, CompileKey, dispatch, compile
  - `tests/kernels/attention/test_deepseek_v41_combine_topk_swa_warmup.py` added +102/-0 (102 lines); hunks: -0,0 +1,102; symbols: _vllm_config, _record_compiles, hook, _int32
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/common/ops/cache_utils.py
@@ -872,26 +872,10 @@ def combine_topk_swa_indices(
-# Representative pointer alignment variants for Triton pointer specialization.
+# Representative topk_indices alignment variants for Triton specialization.
-    dict(
-        topk_indices=True,
-        query_start_loc=True,
-        seq_lens=True,
diff -- tests/kernels/attention/test_deepseek_v41_combine_topk_swa_warmup.py
@@ -0,0 +1,102 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""CombineTopkSwaIndicesKernel warmup must cover the pointer alignments that the
+chunked sparse prefill passes at runtime."""
+from contextlib import contextmanager
+from types import SimpleNamespace
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +12/-28
  - tests: `tests/kernels/attention/test_deepseek_v41_combine_topk_swa_warmup.py` added +102/-0
- Risk and verification: The selected diff files include tests in `tests/kernels/attention/test_deepseek_v41_combine_topk_swa_warmup.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #66644 - [ROCm][DSv4.1] Wire AITER MegaMoE into the V4.1 model

- Link: https://github.com/vllm-project/vllm/pull/66644
- Status/date: merged / 2026-11-10
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v41_amd_replay_forward.py`, `vllm/models/deepseek_v41/amd/dspark.py`, `vllm/models/deepseek_v41/amd/model.py`; associated commits `71a550ecd4ce`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +17/-9, 106 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/model.py` modified +8/-8 (16 lines); hunks: -61,6 +61,7; -150,9 +151,9 @@ def __init__(; symbols: __init__, forward, get_expert_mapping, finalize_mega_moe_weights, touching `__init__, forward, get_expert_mapping`; `vllm/models/deepseek_v41/amd/dspark.py` modified +7/-0 (7 lines); hunks: -43,6 +43,7; -308,6 +309,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, load_weights, process_weights_after_loading, _remap_dspark_name, touching `__init__, load_weights, process_weights_after_loading`; `tests/models/test_deepseek_v41_amd_replay_forward.py` modified +1/-0 (1 lines); hunks: -213,6 +213,7 @@ def _model(monkeypatch):; symbols: _model, touching `_model`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/model.py` modified +8/-8 (16 lines); hunks: -61,6 +61,7; -150,9 +151,9 @@ def __init__(; symbols: __init__, forward, get_expert_mapping, finalize_mega_moe_weights
  - `vllm/models/deepseek_v41/amd/dspark.py` modified +7/-0 (7 lines); hunks: -43,6 +43,7; -308,6 +309,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, load_weights, process_weights_after_loading, _remap_dspark_name
  - `tests/models/test_deepseek_v41_amd_replay_forward.py` modified +1/-0 (1 lines); hunks: -213,6 +213,7 @@ def _model(monkeypatch):; symbols: _model
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/model.py
@@ -61,6 +61,7 @@
+from vllm.models.deepseek_v4.amd.mega_moe import finalize_mega_moe_weights
@@ -150,9 +151,9 @@ def __init__(
-            self.experts.router.bias_vl = self.gate.bias_vl
-            self.experts.router.image_sentinel_lo = self.image_sentinel_lo
-        self.use_mega_moe = False
+            if not self.use_mega_moe:
diff -- vllm/models/deepseek_v41/amd/dspark.py
@@ -43,6 +43,7 @@
+from vllm.models.deepseek_v4.amd.mega_moe import finalize_mega_moe_weights
@@ -308,6 +309,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
+        self.use_mega_moe = vllm_config.kernel_config.moe_backend == "aiter_mega_moe"
@@ -421,6 +423,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
+            routed_experts_prefix="" if self.use_mega_moe else "routed_experts",
@@ -509,6 +512,10 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
diff -- tests/models/test_deepseek_v41_amd_replay_forward.py
@@ -213,6 +213,7 @@ def _model(monkeypatch):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/model.py` modified +8/-8; `vllm/models/deepseek_v41/amd/dspark.py` modified +7/-0
  - tests: `tests/models/test_deepseek_v41_amd_replay_forward.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/models/test_deepseek_v41_amd_replay_forward.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #63893 - [ROCm][Perf][DSv4.1] Mono: tuned K1 at TP4

- Link: https://github.com/vllm-project/vllm/pull/63893
- Status/date: merged / 2026-11-10
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_dsv41_mono_numerics.py`, `vllm/models/deepseek_v41/amd/mono/README.md`, `vllm/models/deepseek_v41/amd/mono/attention/front.py`, `vllm/models/deepseek_v41/amd/mono/layer.py`, `vllm/models/deepseek_v41/amd/mono/runner.py`; associated commits `d8e1cbb09a9e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +55/-37, 285 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/mono/layer.py` modified +30/-14 (44 lines); hunks: -104,8 +104,8 @@ class MonoBuild:; -117,6 +117,14 @@ def tuned(self) -> bool:; symbols: MonoBuild, tuned, tuned_front, _moe_key, touching `MonoBuild, tuned, tuned_front`; `vllm/models/deepseek_v41/amd/mono/runner.py` modified +16/-15 (31 lines); hunks: -219,7 +219,7 @@ def __init__(; -250,14 +250,17 @@ def __init__(; symbols: __init__, scratch, touching `__init__, scratch`; `tests/models/test_dsv41_mono_numerics.py` modified +5/-5 (10 lines); hunks: -397,10 +397,9 @@ def moe_out(x):; -518,7 +517,7 @@ def top6(x):; symbols: moe_out, top6, touching `moe_out, top6`; `vllm/models/deepseek_v41/amd/mono/README.md` modified +3/-2 (5 lines); hunks: -30,8 +30,9 @@ new, reading vLLM's KV records and weights as loaded..
- Code diff details:
  - `vllm/models/deepseek_v41/amd/mono/layer.py` modified +30/-14 (44 lines); hunks: -104,8 +104,8 @@ class MonoBuild:; -117,6 +117,14 @@ def tuned(self) -> bool:; symbols: MonoBuild, tuned, tuned_front, _moe_key
  - `vllm/models/deepseek_v41/amd/mono/runner.py` modified +16/-15 (31 lines); hunks: -219,7 +219,7 @@ def __init__(; -250,14 +250,17 @@ def __init__(; symbols: __init__, scratch
  - `tests/models/test_dsv41_mono_numerics.py` modified +5/-5 (10 lines); hunks: -397,10 +397,9 @@ def moe_out(x):; -518,7 +517,7 @@ def top6(x):; symbols: moe_out, top6
  - `vllm/models/deepseek_v41/amd/mono/README.md` modified +3/-2 (5 lines); hunks: -30,8 +30,9 @@ new, reading vLLM's KV records and weights as loaded.
  - `vllm/models/deepseek_v41/amd/mono/attention/front.py` modified +1/-1 (2 lines); hunks: -112,7 +112,7 @@ class FrontBuild:; symbols: FrontBuild, plus
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/mono/layer.py
@@ -104,8 +104,8 @@ class MonoBuild:
-        are on (bit-exact against the generic ones), every other build compiles
-        the generic code. Its scratch layout is its own (`scratch_layout`)."""
+        are on (bit-exact against the generic ones). Its scratch layout is its
+        own (`scratch_layout`)."""
@@ -117,6 +117,14 @@ def tuned(self) -> bool:
+    @property
diff -- vllm/models/deepseek_v41/amd/mono/runner.py
@@ -219,7 +219,7 @@ def __init__(
-        self._scratch: dict[tuple[int, bool], torch.Tensor] = {}
+        self._scratch: dict[tuple[int, bool, bool], torch.Tensor] = {}
@@ -250,14 +250,17 @@ def __init__(
-        self._tuned_flags: dict = {}  # (width, ratio) -> ``MonoBuild.tuned``
+        self._builds: dict[tuple[int, int], MonoBuild] = {}
-    def scratch(self, tokens: int, tuned: bool = False) -> torch.Tensor:
diff -- tests/models/test_dsv41_mono_numerics.py
@@ -397,10 +397,9 @@ def moe_out(x):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/mono/layer.py` modified +30/-14; `vllm/models/deepseek_v41/amd/mono/runner.py` modified +16/-15; `vllm/models/deepseek_v41/amd/mono/README.md` modified +3/-2; `vllm/models/deepseek_v41/amd/mono/attention/front.py` modified +1/-1
  - tests: `tests/models/test_dsv41_mono_numerics.py` modified +5/-5
- Risk and verification: The selected diff files include tests in `tests/models/test_dsv41_mono_numerics.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #64153 - [ROCm][Perf][DSv4.1] Mono: batch TP8 K2's X8 copies, load its push's peer bases late

- Link: https://github.com/vllm-project/vllm/pull/64153
- Status/date: merged / 2026-11-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/amd/mono/layer.py`, `vllm/models/deepseek_v41/amd/mono/stages/moe.py`; associated commits `bdc7e1052a15`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +4/-14, 51 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +3/-13 (16 lines); hunks: -1146,20 +1146,14 @@ def load_x8_rows(c, words_mb, codes_mb, xl, xsl, token_o...; -1175,9 +1169,6 @@ def load_x8_rows(c, words_mb, codes_mb, xl, xsl, token_of,...; symbols: load_x8_rows, moe_context, touching `load_x8_rows, moe_context`; `vllm/models/deepseek_v41/amd/mono/layer.py` modified +1/-1 (2 lines); hunks: -698,7 +698,7 @@ def mark(point, core_clock=False):; symbols: mark, touching `mark`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +3/-13 (16 lines); hunks: -1146,20 +1146,14 @@ def load_x8_rows(c, words_mb, codes_mb, xl, xsl, token_o...; -1175,9 +1169,6 @@ def load_x8_rows(c, words_mb, codes_mb, xl, xsl, token_of,...; symbols: load_x8_rows, moe_context
  - `vllm/models/deepseek_v41/amd/mono/layer.py` modified +1/-1 (2 lines); hunks: -698,7 +698,7 @@ def mark(point, core_clock=False):; symbols: mark
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/mono/stages/moe.py
@@ -1146,20 +1146,14 @@ def load_x8_rows(c, words_mb, codes_mb, xl, xsl, token_of, live):
-    if const_expr(tuned and isinstance(live, int)):
+    batched = tuned or (c["push_bases"] is not None and not GFX942)
+    if const_expr(batched and isinstance(live, int)):
-    got, x8all = [], c["push_bases"] and not GFX942 and isinstance(live, int)
-        for i in range_constexpr(-(-live * quads // THREADS) if x8all else 0):
-            q = fx.Uint32(fx.min(tid + THREADS * i, live * quads - 1))
diff -- vllm/models/deepseek_v41/amd/mono/layer.py
@@ -698,7 +698,7 @@ def mark(point, core_clock=False):
-    cb["push_bases"] = a.get("push_bases") if tp == 4 else None
+    cb["push_bases"] = a.get("push_bases") if tp in (4, 8) else None
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +3/-13; `vllm/models/deepseek_v41/amd/mono/layer.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/amd/mono/stages/moe.py`, `vllm/models/deepseek_v41/amd/mono/layer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #66652 - [Perf][DSv4.1] CuTe DSL mHC boundary for decode batches up to 336 tokens

- Link: https://github.com/vllm-project/vllm/pull/66652
- Status/date: merged / 2026-11-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/nvidia/model.py`, `vllm/models/deepseek_v41/nvidia/ops/mhc.py`, `vllm/models/deepseek_v41/nvidia/ops/mhc_boundary.py`; associated commits `2858aa5901cc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +1303/-15, 1458 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/ops/mhc_boundary.py` added +1200/-0 (1200 lines); hunks: -0,0 +1,1200; symbols: _asm, _fields, lds_v4_u32, lds_v4_f32, touching `_asm, _fields, lds_v4_u32`; `vllm/models/deepseek_v41/nvidia/ops/mhc.py` modified +38/-2 (40 lines); hunks: -2,7 +2,7; -21,6 +21,7; symbols: mhc_pre_delayed_overlap, mhc_boundary_weight, _mhc_shifted_post_pre_boundary, mhc_shifted_post_pre, touching `mhc_pre_delayed_overlap, mhc_boundary_weight, _mhc_shifted_post_pre_boundary`; `vllm/models/deepseek_v41/nvidia/model.py` modified +21/-0 (21 lines); hunks: -113,6 +113,7; -497,6 +498,23 @@ def __init__(; symbols: __init__, process_weights_after_loading, forward, touching `__init__, process_weights_after_loading, forward`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/ops/mhc_boundary.py` added +1200/-0 (1200 lines); hunks: -0,0 +1,1200; symbols: _asm, _fields, lds_v4_u32, lds_v4_f32
  - `vllm/models/deepseek_v41/nvidia/ops/mhc.py` modified +38/-2 (40 lines); hunks: -2,7 +2,7; -21,6 +21,7; symbols: mhc_pre_delayed_overlap, mhc_boundary_weight, _mhc_shifted_post_pre_boundary, mhc_shifted_post_pre
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +21/-0 (21 lines); hunks: -113,6 +113,7; -497,6 +498,23 @@ def __init__(; symbols: __init__, process_weights_after_loading, forward
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/ops/mhc_boundary.py
@@ -0,0 +1,1200 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# Adapted from TensorRT-LLM (tensorrt_llm/_torch/kernels/blackwell/mhc/mhc_boundary.py),
+# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0.
+"""DeepSeek-V4.1 shifted mHC boundary for decode-size batches (CuTe DSL).
+The hidden dimension is split into 16 slices. For every token, a slice's CTA updates its
diff -- vllm/models/deepseek_v41/nvidia/ops/mhc.py
@@ -2,7 +2,7 @@
-from functools import partial
+from functools import cache, partial
@@ -21,6 +21,7 @@
+from vllm.utils.import_utils import has_cutedsl
@@ -189,6 +190,29 @@ def mhc_pre_delayed_overlap(
+def mhc_boundary_weight(
diff -- vllm/models/deepseek_v41/nvidia/model.py
@@ -113,6 +113,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/ops/mhc_boundary.py` added +1200/-0; `vllm/models/deepseek_v41/nvidia/ops/mhc.py` modified +38/-2; `vllm/models/deepseek_v41/nvidia/model.py` modified +21/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/nvidia/ops/mhc_boundary.py`, `vllm/models/deepseek_v41/nvidia/ops/mhc.py`, `vllm/models/deepseek_v41/nvidia/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #64152 - [ROCm][Perf][DSv4.1] Mono: tuned K1 at TP8

- Link: https://github.com/vllm-project/vllm/pull/64152
- Status/date: merged / 2026-11-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/amd/mono/README.md`, `vllm/models/deepseek_v41/amd/mono/layer.py`; associated commits `bcd6bd810f77`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +4/-4, 22 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/mono/README.md` modified +3/-3 (6 lines); hunks: -30,9 +30,9 @@ new, reading vLLM's KV records and weights as loaded.; `vllm/models/deepseek_v41/amd/mono/layer.py` modified +1/-1 (2 lines); hunks: -122,7 +122,7 @@ def tuned_front(self) -> bool:; symbols: tuned_front, touching `tuned_front`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/mono/README.md` modified +3/-3 (6 lines); hunks: -30,9 +30,9 @@ new, reading vLLM's KV records and weights as loaded.
  - `vllm/models/deepseek_v41/amd/mono/layer.py` modified +1/-1 (2 lines); hunks: -122,7 +122,7 @@ def tuned_front(self) -> bool:; symbols: tuned_front
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/mono/README.md
@@ -30,9 +30,9 @@ new, reading vLLM's KV records and weights as loaded.
-  layout of their own. At TP4 every layer's K1 (the DSpark draft's too) takes
-  its tuned paths (`MonoBuild.tuned_front`). `MonoBuild.generic` builds the
-  generic code for them too: the numerics test's bit-for-bit reference.
+  layout of their own. At TP4 and TP8 every layer's K1 (the DSpark draft's too)
+  takes its tuned paths (`MonoBuild.tuned_front`). `MonoBuild.generic` builds
+  the generic code for them too: the numerics test's bit-for-bit reference.
diff -- vllm/models/deepseek_v41/amd/mono/layer.py
@@ -122,7 +122,7 @@ def tuned_front(self) -> bool:
-            get_cdna_version() == 4 and not self.generic and self.tp == 4
+            get_cdna_version() == 4 and not self.generic and self.tp in (4, 8)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/mono/README.md` modified +3/-3; `vllm/models/deepseek_v41/amd/mono/layer.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/amd/mono/README.md`, `vllm/models/deepseek_v41/amd/mono/layer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #66848 - [Bugfix][Tokenizers] Raise ValueError on unknown message role in deepseek_v41_encoding

- Link: https://github.com/vllm-project/vllm/pull/66848
- Status/date: merged / 2026-11-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tokenizers_/test_deepseek_v41.py`, `vllm/tokenizers/deepseek_v41_encoding.py`; associated commits `32cdd79b0ca8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +20/-4, 49 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tokenizers_/test_deepseek_v41.py` modified +12/-0 (12 lines); hunks: -511,3 +511,15 @@ def encode(**kwargs):; symbols: encode, test_continue_final_message_requires_assistant, test_deepseek_v41_unknown_role_raises_value_error, touching `encode, test_continue_final_message_requires_assistant, test_deepseek_v41_unknown_role_raises_value_error`; `vllm/tokenizers/deepseek_v41_encoding.py` modified +1/-1 (2 lines); hunks: -502,7 +502,7 @@ def render_message(; symbols: render_message, touching `render_message`.
- Code diff details:
  - `tests/tokenizers_/test_deepseek_v41.py` modified +12/-0 (12 lines); hunks: -511,3 +511,15 @@ def encode(**kwargs):; symbols: encode, test_continue_final_message_requires_assistant, test_deepseek_v41_unknown_role_raises_value_error
  - `vllm/tokenizers/deepseek_v41_encoding.py` modified +1/-1 (2 lines); hunks: -502,7 +502,7 @@ def render_message(; symbols: render_message
- Key code excerpts:

```diff
diff -- tests/tokenizers_/test_deepseek_v41.py
@@ -511,3 +511,15 @@ def encode(**kwargs):
+@pytest.mark.skip_global_cleanup
+def test_deepseek_v41_unknown_role_raises_value_error():
+    # Invalid roles are client errors: they must surface as ValueError
+    # (mapped to HTTP 400 by the OpenAI serving layer), not
+    # NotImplementedError (mapped to HTTP 501).
+    with pytest.raises(ValueError, match="Invalid role: SYSTEM"):
diff -- vllm/tokenizers/deepseek_v41_encoding.py
@@ -502,7 +502,7 @@ def render_message(
-        raise NotImplementedError(f"Unknown role: {role}")
+        raise ValueError(f"Invalid role: {role}")
```

- Extracted files (not manually reviewed):
  - tests: `tests/tokenizers_/test_deepseek_v41.py` modified +12/-0
  - runtime: `vllm/tokenizers/deepseek_v41_encoding.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `tests/tokenizers_/test_deepseek_v41.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #61530 - [Model][DSV4.1] Support MXFP4-packed Engram embedding tables

- Link: https://github.com/vllm-project/vllm/pull/61530
- Status/date: merged / 2026-11-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/evals/gsm8k/configs/DeepSeek-V4.1-Flash-NVFP4-DSpark-TP4.yaml`, `vllm/models/deepseek_v41/common/engram.py`; associated commits `3ec1b24a7516`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +309/-52, 696 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/common/engram.py` modified +89/-26 (115 lines); hunks: -210,6 +210,22 @@ def __init__(self, config) -> None:; -532,8 +548,9 @@ def _engram_lookup_kernel(; symbols: __init__, _engram_lookup_kernel, DPSharedEngramStorage, touching `__init__, _engram_lookup_kernel, DPSharedEngramStorage`; `tests/evals/gsm8k/configs/DeepSeek-V4.1-Flash-NVFP4-DSpark-TP4.yaml` modified +0/-3 (3 lines); hunks: -7,10 +7,7 @@ min_acceptance_length: 2.5; `tests/kernels/test_engram.py` modified +141/-7 (148 lines); hunks: -17,11 +17,13; -690,9 +692,20 @@ def _reference_lookup(weight, scale_inv, ids, start, end, b...; symbols: _reference_lookup, _make_embedding, _decode_e2m1, touching `_reference_lookup, _make_embedding, _decode_e2m1`.
- Code diff details:
  - `vllm/models/deepseek_v41/common/engram.py` modified +89/-26 (115 lines); hunks: -210,6 +210,22 @@ def __init__(self, config) -> None:; -532,8 +548,9 @@ def _engram_lookup_kernel(; symbols: __init__, _engram_lookup_kernel, DPSharedEngramStorage
  - `tests/evals/gsm8k/configs/DeepSeek-V4.1-Flash-NVFP4-DSpark-TP4.yaml` modified +0/-3 (3 lines); hunks: -7,10 +7,7 @@ min_acceptance_length: 2.5
  - `tests/kernels/test_engram.py` modified +141/-7 (148 lines); hunks: -17,11 +17,13; -690,9 +692,20 @@ def _reference_lookup(weight, scale_inv, ids, start, end, b...; symbols: _reference_lookup, _make_embedding, _decode_e2m1
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/common/engram.py
@@ -210,6 +210,22 @@ def __init__(self, config) -> None:
+        quant = getattr(config, "quantization_config", None) or {}
+        embed_quant = quant.get("engram_embed_quant", "fp8")
+        if embed_quant not in ("fp8", "mxfp4"):
+            raise ValueError(f"Unsupported engram_embed_quant {embed_quant!r}")
+        for key, expected in (
+            ("engram_embed_block_size", 32),
diff -- tests/evals/gsm8k/configs/DeepSeek-V4.1-Flash-NVFP4-DSpark-TP4.yaml
@@ -7,10 +7,7 @@ min_acceptance_length: 2.5
-# Pinned to the revision before the checkpoint stored its Engram tables as
-# MXFP4, which vLLM cannot load until #61530 lands. Unpin with #61530.
-  --revision 3431dde3247c13b5957f682b1e3c6fcae2566079
diff -- tests/kernels/test_engram.py
@@ -17,11 +17,13 @@
+    EngramLayout,
+from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config
@@ -690,9 +692,20 @@ def _reference_lookup(weight, scale_inv, ids, start, end, block=32):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/common/engram.py` modified +89/-26
  - tests: `tests/evals/gsm8k/configs/DeepSeek-V4.1-Flash-NVFP4-DSpark-TP4.yaml` modified +0/-3; `tests/kernels/test_engram.py` modified +141/-7
- Risk and verification: The selected diff files include tests in `tests/evals/gsm8k/configs/DeepSeek-V4.1-Flash-NVFP4-DSpark-TP4.yaml`, `tests/kernels/test_engram.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #66552 - [Perf][DSv4.1] Engram: 128-row lookup tiles; split GPU tables across engines

- Link: https://github.com/vllm-project/vllm/pull/66552
- Status/date: merged / 2026-11-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/common/engram.py`, `vllm/models/deepseek_v41/nvidia/ops/engram_fabric_table.py`; associated commits `2acfc19eeb6a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +479/-87, 932 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/common/engram.py` modified +180/-57 (237 lines); hunks: -25,6 +25,8; -548,9 +550,11 @@ def _engram_lookup_kernel(; symbols: _engram_lookup_kernel, gather_errors, EngramPeerGroup, __init__, touching `_engram_lookup_kernel, gather_errors, EngramPeerGroup`; `vllm/models/deepseek_v41/nvidia/ops/engram_fabric_table.py` renamed +76/-14 (90 lines); hunks: -1,9 +1,10; -17,21 +18,25; symbols: ExportedHostTable, fabric_host_memory_supported, _create_table, _map_table, touching `ExportedHostTable, fabric_host_memory_supported, _create_table`; `vllm/config/engram.py` modified +43/-1 (44 lines); hunks: -61,6 +61,18 @@ class EngramConfig:; -69,6 +81,12 @@ def _validate_shared_memory(self) -> Self:; symbols: EngramConfig, _validate_shared_memory, verify_model_config, touching `EngramConfig, _validate_shared_memory, verify_model_config`; `tests/kernels/test_engram.py` modified +10/-4 (14 lines); hunks: -875,15 +875,19 @@ def gather(local, dim):; -895,7 +899,8 @@ def test_engram_lookup_reuses_jit_across_token_shapes():; symbols: gather, test_engram_lookup_reuses_jit_across_token_shapes, test_engram_lookup_matches_torch, touching `gather, test_engram_lookup_reuses_jit_across_token_shapes, test_engram_lookup_matches_torch`.
- Code diff details:
  - `vllm/models/deepseek_v41/common/engram.py` modified +180/-57 (237 lines); hunks: -25,6 +25,8; -548,9 +550,11 @@ def _engram_lookup_kernel(; symbols: _engram_lookup_kernel, gather_errors, EngramPeerGroup, __init__
  - `vllm/models/deepseek_v41/nvidia/ops/engram_fabric_table.py` renamed +76/-14 (90 lines); hunks: -1,9 +1,10; -17,21 +18,25; symbols: ExportedHostTable, fabric_host_memory_supported, _create_table, _map_table
  - `vllm/config/engram.py` modified +43/-1 (44 lines); hunks: -61,6 +61,18 @@ class EngramConfig:; -69,6 +81,12 @@ def _validate_shared_memory(self) -> Self:; symbols: EngramConfig, _validate_shared_memory, verify_model_config
  - `tests/kernels/test_engram.py` modified +10/-4 (14 lines); hunks: -875,15 +875,19 @@ def gather(local, dim):; -895,7 +899,8 @@ def test_engram_lookup_reuses_jit_across_token_shapes():; symbols: gather, test_engram_lookup_reuses_jit_across_token_shapes, test_engram_lookup_matches_torch
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/common/engram.py
@@ -25,6 +25,8 @@
+from datetime import timedelta
+from functools import cache
@@ -548,9 +550,11 @@ def _engram_lookup_kernel(
+    WORD: tl.constexpr = tl.uint8,
-    """Gather FP8 or MXFP4 rows; packed output supports FP8 tables only.
+    """Gather FP8 or MXFP4 rows as dequantized BF16, or FP8 rows as packed
diff -- vllm/models/deepseek_v41/nvidia/ops/engram_fabric_table.py
@@ -1,9 +1,10 @@
-"""Engram host tables in host-NUMA cuMem, shared across DP ranks by FABRIC handle.
+"""Engram tables in cuMem, shared between processes by FABRIC handle.
-GPUs map cuMem host memory with 2M pages instead of the 64K pages of a registered
-/dev/shm mapping, so random row lookups miss the TLB far less.
+Host tables: one copy in host-NUMA memory per node-local DP group, which GPUs map
+with 2M pages instead of /dev/shm's 64K pages, so row lookups miss the TLB less.
diff -- vllm/config/engram.py
@@ -61,6 +61,18 @@ class EngramConfig:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/common/engram.py` modified +180/-57; `vllm/models/deepseek_v41/nvidia/ops/engram_fabric_table.py` renamed +76/-14; `vllm/config/engram.py` modified +43/-1
  - tests: `tests/kernels/test_engram.py` modified +10/-4
- Risk and verification: The selected diff files include tests in `tests/kernels/test_engram.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #61869 - [Perf][DSv4.1] DSpark draft on the specialized decode

- Link: https://github.com/vllm-project/vllm/pull/61869
- Status/date: merged / 2026-11-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/deepseek_v41/nvidia/specialized_decode/test_kernels.py`, `tests/models/deepseek_v41/nvidia/specialized_decode/test_layers.py`, `tests/models/deepseek_v41/nvidia/specialized_decode/test_numerics.py`, `vllm/models/deepseek_v41/nvidia/dspark.py`, `vllm/models/deepseek_v41/nvidia/specialized_decode/AGENTS.md` and 19 files; associated commits `5d9470252e94`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +2489/-95, 3217 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/specialized_decode/sampling/sharded_markov_cute.py` added +1048/-0 (1048 lines); hunks: -0,0 +1,1048; symbols: _asm, _values, _fields, load_v4, touching `_asm, _values, _fields`; `vllm/models/deepseek_v41/nvidia/specialized_decode/sampling/sharded_markov.py` added +541/-0 (541 lines); hunks: -0,0 +1,541; symbols: _shard_noise_kernel, _kernel, _all_ranks_true, unsupported_reason, touching `_shard_noise_kernel, _kernel, _all_ranks_true`; `vllm/models/deepseek_v41/nvidia/specialized_decode/runtime/draft.py` added +213/-0 (213 lines); hunks: -0,0 +1,213; symbols: check_low_batch_graph, DraftLayerPlan, DraftDecode, __init__, touching `check_low_batch_graph, DraftLayerPlan, DraftDecode`; `vllm/models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_finalize_cute.py` added +147/-0 (147 lines); hunks: -0,0 +1,147; symbols: fma_rn, RoutedExpertFinalize, __call__, kernel, touching `fma_rn, RoutedExpertFinalize, __call__`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/specialized_decode/sampling/sharded_markov_cute.py` added +1048/-0 (1048 lines); hunks: -0,0 +1,1048; symbols: _asm, _values, _fields, load_v4
  - `vllm/models/deepseek_v41/nvidia/specialized_decode/sampling/sharded_markov.py` added +541/-0 (541 lines); hunks: -0,0 +1,541; symbols: _shard_noise_kernel, _kernel, _all_ranks_true, unsupported_reason
  - `vllm/models/deepseek_v41/nvidia/specialized_decode/runtime/draft.py` added +213/-0 (213 lines); hunks: -0,0 +1,213; symbols: check_low_batch_graph, DraftLayerPlan, DraftDecode, __init__
  - `vllm/models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_finalize_cute.py` added +147/-0 (147 lines); hunks: -0,0 +1,147; symbols: fma_rn, RoutedExpertFinalize, __call__, kernel
  - `tests/models/deepseek_v41/nvidia/specialized_decode/test_kernels.py` modified +129/-1 (130 lines); hunks: -70,7 +70,12; -255,7 +260,8 @@ def _fma_finalize(rows: torch.Tensor, permuted: torch.Tensor...; symbols: _fma_finalize, test_routed_experts_match_flashinfer, run, tensors
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/specialized_decode/sampling/sharded_markov_cute.py
@@ -0,0 +1,1048 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""DSpark's sequential Markov sampling for a small batch, in CuTe DSL.
+The kernel samples up to 8 request rows, with the Markov head sharded by
+vocabulary across the tensor-parallel ranks (`sharded_markov.py` explains the
+design). It is compiled for a number of draft positions `steps` (1..8) and
diff -- vllm/models/deepseek_v41/nvidia/specialized_decode/sampling/sharded_markov.py
@@ -0,0 +1,541 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""DSpark Markov sampling with the Markov head sharded by vocabulary.
+After the DSpark backbone produces the base logits of its `N` draft
+positions, the draft tokens are drawn one position at a time: the bias
+`markov_head @ markov_embed[previous token]` (`[V, r]` by `[r]`; 66 MB of
diff -- vllm/models/deepseek_v41/nvidia/specialized_decode/runtime/draft.py
@@ -0,0 +1,213 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/specialized_decode/sampling/sharded_markov_cute.py` added +1048/-0; `vllm/models/deepseek_v41/nvidia/specialized_decode/sampling/sharded_markov.py` added +541/-0; `vllm/models/deepseek_v41/nvidia/specialized_decode/runtime/draft.py` added +213/-0; `vllm/models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_finalize_cute.py` added +147/-0; `vllm/models/deepseek_v41/nvidia/dspark.py` modified +88/-5; `vllm/models/deepseek_v41/nvidia/specialized_decode/runtime/decode.py` modified +40/-18
  - tests: `tests/models/deepseek_v41/nvidia/specialized_decode/test_kernels.py` modified +129/-1
- Risk and verification: The selected diff files include tests in `tests/models/deepseek_v41/nvidia/specialized_decode/test_kernels.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #64883 - [ROCm][Perf][DSv4.1] Mono: tuned K2 FFN seam at TP4 / TP8

- Link: https://github.com/vllm-project/vllm/pull/64883
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_dsv41_mono_numerics.py`, `vllm/models/deepseek_v41/amd/mono/README.md`, `vllm/models/deepseek_v41/amd/mono/layer.py`, `vllm/models/deepseek_v41/amd/mono/runner.py`, `vllm/models/deepseek_v41/amd/mono/stages/moe.py`; associated commits `8f0a381fdca1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +42/-15, 151 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_dsv41_mono_numerics.py` modified +16/-4 (20 lines); hunks: -568,11 +568,23 @@ def top6(x):; symbols: top6, touching `top6`; `vllm/models/deepseek_v41/amd/mono/layer.py` modified +14/-6 (20 lines); hunks: -70,8 +70,9; -125,6 +126,12 @@ def tuned_front(self) -> bool:; symbols: tuned_front, tuned_seam, _moe_key, mark, touching `tuned_front, tuned_seam, _moe_key`; `vllm/models/deepseek_v41/amd/mono/README.md` modified +6/-3 (9 lines); hunks: -31,8 +31,10 @@ new, reading vLLM's KV records and weights as loaded.; -51,7 +53,8 @@ new, reading vLLM's KV records and weights as loaded.; `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +5/-2 (7 lines); hunks: -442,9 +442,12 @@ def stage_route(c, t):; -470,7 +473,7 @@ def stage_route(c, t):; symbols: stage_route, touching `stage_route`.
- Code diff details:
  - `tests/models/test_dsv41_mono_numerics.py` modified +16/-4 (20 lines); hunks: -568,11 +568,23 @@ def top6(x):; symbols: top6
  - `vllm/models/deepseek_v41/amd/mono/layer.py` modified +14/-6 (20 lines); hunks: -70,8 +70,9; -125,6 +126,12 @@ def tuned_front(self) -> bool:; symbols: tuned_front, tuned_seam, _moe_key, mark
  - `vllm/models/deepseek_v41/amd/mono/README.md` modified +6/-3 (9 lines); hunks: -31,8 +31,10 @@ new, reading vLLM's KV records and weights as loaded.; -51,7 +53,8 @@ new, reading vLLM's KV records and weights as loaded.
  - `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +5/-2 (7 lines); hunks: -442,9 +442,12 @@ def stage_route(c, t):; -470,7 +473,7 @@ def stage_route(c, t):; symbols: stage_route
  - `vllm/models/deepseek_v41/amd/mono/runner.py` modified +1/-0 (1 lines); hunks: -333,6 +333,7 @@ def ffn_kernel(self, tokens: int, experts: int, topk: int):; symbols: ffn_kernel
- Key code excerpts:

```diff
diff -- tests/models/test_dsv41_mono_numerics.py
@@ -568,11 +568,23 @@ def top6(x):
-        f = runner.ffn(mw, part, res, post, comb, attn_pre)
-        torch.testing.assert_close(f[1], res2, rtol=2**-8, atol=1e-6)
-        # the FFN launch is a generic build: it writes the generic scratch
+        # (its seam tuned at TP4 / TP8: bit for bit the generic build's; both
+        # write the generic scratch)
-        normed = runner.scratch(M)[off : off + M * HIDDEN * 2].view(bf).view(M, HIDDEN)
diff -- vllm/models/deepseek_v41/amd/mono/layer.py
@@ -70,8 +70,9 @@
-# three task loops (push, reduce and slice, then gate, then norm) end at the
-# next three points, and the MoE's seven stages (moe.TL_STAGES) at the seven
+# three task loops (push, reduce and slice, then gate, then norm; a tuned seam
+# runs the norms before the gates) end at the next three points, and the MoE's
+# seven stages (moe.TL_STAGES) at the seven
@@ -125,6 +126,12 @@ def tuned_front(self) -> bool:
diff -- vllm/models/deepseek_v41/amd/mono/README.md
@@ -31,8 +31,10 @@ new, reading vLLM's KV records and weights as loaded.
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_dsv41_mono_numerics.py` modified +16/-4
  - runtime: `vllm/models/deepseek_v41/amd/mono/layer.py` modified +14/-6; `vllm/models/deepseek_v41/amd/mono/README.md` modified +6/-3; `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +5/-2; `vllm/models/deepseek_v41/amd/mono/runner.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/models/test_dsv41_mono_numerics.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65373 - Share DeepSeek V4.1 CPU KV across TP ranks

- Link: https://github.com/vllm-project/vllm/pull/65373
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v41_pcp.py`, `vllm/models/deepseek_v41/compressor.py`; associated commits `9a77b4201bc4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +35/-0, 56 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_deepseek_v41_pcp.py` modified +34/-0 (34 lines); hunks: -9,6 +9,7; -17,6 +18,39; symbols: test_cache_specs_declare_tp_replication, touching `test_cache_specs_declare_tp_replication`; `vllm/models/deepseek_v41/compressor.py` modified +1/-0 (1 lines); hunks: -260,6 +260,7 @@ def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCa...; symbols: get_kv_cache_spec, touching `get_kv_cache_spec`.
- Code diff details:
  - `tests/models/test_deepseek_v41_pcp.py` modified +34/-0 (34 lines); hunks: -9,6 +9,7; -17,6 +18,39; symbols: test_cache_specs_declare_tp_replication
  - `vllm/models/deepseek_v41/compressor.py` modified +1/-0 (1 lines); hunks: -260,6 +260,7 @@ def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCa...; symbols: get_kv_cache_spec
- Key code excerpts:

```diff
diff -- tests/models/test_deepseek_v41_pcp.py
@@ -9,6 +9,7 @@
+from vllm.models.deepseek_v41.compressor import CompressorStateCache
@@ -17,6 +18,39 @@
+@pytest.mark.parametrize(
+    "cache_cls",
+    [
+        attention_module.DeepseekV4Attention,
diff -- vllm/models/deepseek_v41/compressor.py
@@ -260,6 +260,7 @@ def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
+            max_tp_shards=1,
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_deepseek_v41_pcp.py` modified +34/-0
  - runtime: `vllm/models/deepseek_v41/compressor.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/models/test_deepseek_v41_pcp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65461 - [ROCm][Perf][DSv4.1] Mono: merge K2(l) and K1(l + 1) into one launch at TP8

- Link: https://github.com/vllm-project/vllm/pull/65461
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_dsv41_mono_decode.py`, `tests/models/test_dsv41_mono_layers.py`, `vllm/models/deepseek_v41/amd/dspark.py`, `vllm/models/deepseek_v41/amd/model.py`, `vllm/models/deepseek_v41/amd/mono/common/sync.py` and 10 files; associated commits `18d8c2ea9728`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +1437/-278, 2300 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/mono/layer.py` modified +740/-195 (935 lines); hunks: -45,7 +45,7; -222,6 +222,7 @@ def place(regions):; symbols: place, scratch_bytes, _layout, peer_half_bytes, touching `place, scratch_bytes, _layout`; `vllm/models/deepseek_v41/amd/mono/runner.py` modified +151/-36 (187 lines); hunks: -22,6 +22,7; -36,6 +37,7; symbols: _ensure_writable_flydsl_cache, __init__, _k1_set, touching `_ensure_writable_flydsl_cache, __init__, _k1_set`; `tests/models/test_dsv41_mono_layers.py` modified +182/-0 (182 lines); hunks: -25,7 +25,9; -53,6 +55,7; symbols: _arch, copies, compare_merged_replays, both, touching `_arch, copies, compare_merged_replays`; `tests/models/test_dsv41_mono_decode.py` modified +175/-0 (175 lines); hunks: -25,6 +25,10 @@ class _Runner:; -91,6 +95,7 @@ def _run(; symbols: _Runner, __init__, merges, forward, touching `_Runner, __init__, merges`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/mono/layer.py` modified +740/-195 (935 lines); hunks: -45,7 +45,7; -222,6 +222,7 @@ def place(regions):; symbols: place, scratch_bytes, _layout, peer_half_bytes
  - `vllm/models/deepseek_v41/amd/mono/runner.py` modified +151/-36 (187 lines); hunks: -22,6 +22,7; -36,6 +37,7; symbols: _ensure_writable_flydsl_cache, __init__, _k1_set
  - `tests/models/test_dsv41_mono_layers.py` modified +182/-0 (182 lines); hunks: -25,7 +25,9; -53,6 +55,7; symbols: _arch, copies, compare_merged_replays, both
  - `tests/models/test_dsv41_mono_decode.py` modified +175/-0 (175 lines); hunks: -25,6 +25,10 @@ class _Runner:; -91,6 +95,7 @@ def _run(; symbols: _Runner, __init__, merges, forward
  - `vllm/models/deepseek_v41/amd/mono_decode.py` modified +85/-17 (102 lines); hunks: -29,6 +29,7; -72,6 +73,10; symbols: _mono_runner, flush, _hooked, link_layers
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/mono/layer.py
@@ -45,7 +45,7 @@
-from .common.ops import bf16_pair, butterfly, fp8_pack4, peer_bases, traced
+from .common.ops import bf16_pair, butterfly, fp8_pack4, fresh, peer_bases, traced
@@ -222,6 +222,7 @@ def place(regions):
+    place({"fmix": (0, s * seam.MIX * 8)})
@@ -238,6 +239,18 @@ def scratch_bytes(
+def _layout(key: MonoBuild) -> dict:
diff -- vllm/models/deepseek_v41/amd/mono/runner.py
@@ -22,6 +22,7 @@
+from vllm.logger import init_logger
@@ -36,6 +37,7 @@
+    build_mono_k2k1,
@@ -44,8 +46,11 @@
+logger = init_logger(__name__)
+MAX_ARG_BLOCKS = 1024
diff -- tests/models/test_dsv41_mono_layers.py
@@ -25,7 +25,9 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/mono/layer.py` modified +740/-195; `vllm/models/deepseek_v41/amd/mono/runner.py` modified +151/-36; `vllm/models/deepseek_v41/amd/mono_decode.py` modified +85/-17; `vllm/models/deepseek_v41/amd/mono/stages/seam.py` modified +64/-22; `vllm/models/deepseek_v41/amd/model.py` modified +22/-1; `vllm/models/deepseek_v41/amd/mono/common/sync.py` modified +7/-5
  - tests: `tests/models/test_dsv41_mono_layers.py` modified +182/-0; `tests/models/test_dsv41_mono_decode.py` modified +175/-0
- Risk and verification: The selected diff files include tests in `tests/models/test_dsv41_mono_layers.py`, `tests/models/test_dsv41_mono_decode.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #67378 - [ROCm][Docs] Add DeepSeek-V4.1-Flash MI355X DP2 AgentX preset with UMBP KV offload

- Link: https://github.com/vllm-project/vllm/pull/67378
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; associated commits `10a854ed6b3b`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +84/-1, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +84/-1 (85 lines).
- Code diff details:
  - `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +84/-1 (85 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +84/-1
- Risk and verification: The matched documentation or recipe is in `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #57985 - [Model] Extend device-side mm normalization to DeepSeekV4 Vision / DeepSeekV41

- Link: https://github.com/vllm-project/vllm/pull/57985
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_deepseek_v4_vl.py`, `vllm/models/deepseek_v4/common/mm_preprocess.py`, `vllm/models/deepseek_v4/common/vision.py`, `vllm/models/deepseek_v4/common/vl_model.py`, `vllm/models/deepseek_v41/amd/vl_model.py` and 8 files; associated commits `cfd86e432065`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +198/-23, 484 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/processing/test_deepseek_v4_vl.py` modified +69/-1 (70 lines); hunks: -1,10 +1,12; -16,14 +18,22; symbols: test_v41_renderer_keeps_reordered_image_data_aligned, test_mm_device_do_normalize, touching `test_v41_renderer_keeps_reordered_image_data_aligned, test_mm_device_do_normalize`; `vllm/models/deepseek_v4/common/mm_preprocess.py` modified +46/-7 (53 lines); hunks: -54,6 +54,14; -157,6 +165,8 @@ def load_image(; symbols: load_image, __init__, __call__, touching `load_image, __init__, __call__`; `vllm/models/deepseek_v41/common/mm_preprocess.py` modified +46/-7 (53 lines); hunks: -49,6 +49,14; -131,6 +139,8 @@ def load_image(; symbols: load_image, __init__, __call__, touching `load_image, __init__, __call__`; `vllm/models/deepseek_v4/common/vision.py` modified +19/-2 (21 lines); hunks: -27,6 +27,10; -89,9 +93,11 @@ def __init__(self, config):; symbols: __init__, forward, enable_mm_device_normalize, touching `__init__, forward, enable_mm_device_normalize`.
- Code diff details:
  - `tests/models/multimodal/processing/test_deepseek_v4_vl.py` modified +69/-1 (70 lines); hunks: -1,10 +1,12; -16,14 +18,22; symbols: test_v41_renderer_keeps_reordered_image_data_aligned, test_mm_device_do_normalize
  - `vllm/models/deepseek_v4/common/mm_preprocess.py` modified +46/-7 (53 lines); hunks: -54,6 +54,14; -157,6 +165,8 @@ def load_image(; symbols: load_image, __init__, __call__
  - `vllm/models/deepseek_v41/common/mm_preprocess.py` modified +46/-7 (53 lines); hunks: -49,6 +49,14; -131,6 +139,8 @@ def load_image(; symbols: load_image, __init__, __call__
  - `vllm/models/deepseek_v4/common/vision.py` modified +19/-2 (21 lines); hunks: -27,6 +27,10; -89,9 +93,11 @@ def __init__(self, config):; symbols: __init__, forward, enable_mm_device_normalize
  - `vllm/models/deepseek_v41/common/vl_cudagraph.py` modified +5/-3 (8 lines); hunks: -236,7 +236,8 @@ def prepare_encoder_cudagraph_capture_inputs(; -275,8 +276,9 @@ def prepare_encoder_cudagraph_replay_buffers(; symbols: prepare_encoder_cudagraph_capture_inputs, prepare_encoder_cudagraph_replay_buffers
- Key code excerpts:

```diff
diff -- tests/models/multimodal/processing/test_deepseek_v4_vl.py
@@ -1,10 +1,12 @@
-"""DeepSeek-V4 VL processing helpers."""
+"""DeepSeek-V4 / V4.1 VL processing helpers."""
+import copy
+import numpy as np
@@ -16,14 +18,22 @@
+from vllm.models.deepseek_v4.common.mm_preprocess import (
diff -- vllm/models/deepseek_v4/common/mm_preprocess.py
@@ -54,6 +54,14 @@
+# Indexed in numpy: uint8 indices are masks in torch
+_NORMALIZE_LUT = (
+    ((torch.arange(256, dtype=torch.float32, device="cpu") / 255 - 0.5) / 0.5)
+    .to(torch.bfloat16)
+    .view(torch.int16)
+    .numpy()
diff -- vllm/models/deepseek_v41/common/mm_preprocess.py
@@ -49,6 +49,14 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/processing/test_deepseek_v4_vl.py` modified +69/-1
  - runtime: `vllm/models/deepseek_v4/common/mm_preprocess.py` modified +46/-7; `vllm/models/deepseek_v41/common/mm_preprocess.py` modified +46/-7; `vllm/models/deepseek_v4/common/vision.py` modified +19/-2; `vllm/models/deepseek_v41/common/vl_cudagraph.py` modified +5/-3; `vllm/models/deepseek_v41/amd/vl_model.py` modified +4/-1; `vllm/models/deepseek_v41/nvidia/vl_model.py` modified +4/-1
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/processing/test_deepseek_v4_vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #63106 - [Feature][DSv4.1] Support arbitrary pipeline stage partitions

- Link: https://github.com/vllm-project/vllm/pull/63106
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v41_pcp.py`, `tests/models/test_deepseek_v41_pipeline.py`, `vllm/models/deepseek_v41/attention.py`, `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py`, `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` and 7 files; associated commits `896a4232405d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +651/-24, 797 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/pipeline.py` added +283/-0 (283 lines); hunks: -0,0 +1,283; symbols: PipelineBoundary, needs_relay, get_pipeline_boundaries, PipelineCache, touching `PipelineBoundary, needs_relay, get_pipeline_boundaries`; `vllm/models/deepseek_v41/nvidia/model.py` modified +99/-15 (114 lines); hunks: -19,6 +19,7; -120,6 +121,7; symbols: __init__, make_empty_intermediate_tensors, forward, touching `__init__, make_empty_intermediate_tensors, forward`; `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py` modified +83/-0 (83 lines); hunks: -292,6 +292,89 @@ def _store_latent(pooled, t, norm_weight, latent, EPS: tl.c...; symbols: _store_latent, copy_pipeline_cache_rows, _copy_pipeline_cache_rows, rope_quant_insert, touching `_store_latent, copy_pipeline_cache_rows, _copy_pipeline_cache_rows`; `tests/models/test_deepseek_v41_pipeline.py` modified +73/-1 (74 lines); hunks: -7,9 +7,81; symbols: pipeline_module, flash_sharing_config, test_every_pipeline_cut_preserves_live_sharing_sources, test_pipeline_state_survives_multiple_hops, touching `pipeline_module, flash_sharing_config, test_every_pipeline_cut_preserves_live_sharing_sources`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/pipeline.py` added +283/-0 (283 lines); hunks: -0,0 +1,283; symbols: PipelineBoundary, needs_relay, get_pipeline_boundaries, PipelineCache
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +99/-15 (114 lines); hunks: -19,6 +19,7; -120,6 +121,7; symbols: __init__, make_empty_intermediate_tensors, forward
  - `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py` modified +83/-0 (83 lines); hunks: -292,6 +292,89 @@ def _store_latent(pooled, t, norm_weight, latent, EPS: tl.c...; symbols: _store_latent, copy_pipeline_cache_rows, _copy_pipeline_cache_rows, rope_quant_insert
  - `tests/models/test_deepseek_v41_pipeline.py` modified +73/-1 (74 lines); hunks: -7,9 +7,81; symbols: pipeline_module, flash_sharing_config, test_every_pipeline_cut_preserves_live_sharing_sources, test_pipeline_state_survives_multiple_hops
  - `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` modified +5/-5 (10 lines); hunks: -544,14 +544,14 @@ def _forward_prefill_mega(; symbols: _forward_prefill_mega
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/pipeline.py
@@ -0,0 +1,283 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Pipeline dependency planning, cache replicas and intermediate tensor transport."""
+from __future__ import annotations
+from dataclasses import dataclass, replace
+from typing import TYPE_CHECKING, Any, cast
diff -- vllm/models/deepseek_v41/nvidia/model.py
@@ -19,6 +19,7 @@
+from vllm.distributed.utils import get_pp_indices
@@ -120,6 +121,7 @@
+from .pipeline import PipelineBoundary, PipelineRelay, get_pipeline_boundaries
@@ -743,6 +745,44 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+        pp_size = self.parallel_config.pipeline_parallel_size
+        boundaries = (
diff -- vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py
@@ -292,6 +292,89 @@ def _store_latent(pooled, t, norm_weight, latent, EPS: tl.constexpr):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/pipeline.py` added +283/-0; `vllm/models/deepseek_v41/nvidia/model.py` modified +99/-15; `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py` modified +83/-0; `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py` modified +5/-5; `vllm/models/deepseek_v41/attention.py` modified +7/-2
  - tests: `tests/models/test_deepseek_v41_pipeline.py` modified +73/-1; `tests/models/test_deepseek_v41_pcp.py` modified +5/-1
- Risk and verification: The selected diff files include tests in `tests/models/test_deepseek_v41_pipeline.py`, `tests/models/test_deepseek_v41_pcp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #61395 - [EPLB] Support heterogeneous DeepSeek V4/V4.1 DSpark draft experts

- Link: https://github.com/vllm-project/vllm/pull/61395
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v4_mega_moe.py`, `vllm/models/deepseek_v4/common/eplb_util.py`, `vllm/models/deepseek_v4/nvidia/dspark.py`, `vllm/models/deepseek_v41/amd/dspark.py`, `vllm/models/deepseek_v41/nvidia/dspark.py`; associated commits `d64414d044a8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 27 files, +1483/-306, 2382 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_deepseek_v4_mega_moe.py` modified +122/-48 (170 lines); hunks: -23,6 +23,9; -323,48 +326,107 @@ def test_deepseek_v4_pwal_hook_finalizes_mhc_broadcast():; symbols: test_deepseek_v4_pwal_hook_finalizes_mhc_broadcast, v4_dspark_config, dspark_draft_config, test_dspark_draft_registers_mixture_of_experts, touching `test_deepseek_v4_pwal_hook_finalizes_mhc_broadcast, v4_dspark_config, dspark_draft_config`; `vllm/models/deepseek_v41/nvidia/dspark.py` modified +18/-2 (20 lines); hunks: -50,12 +50,15; -299,7 +302,7 @@ def _insert_context_kv(; symbols: _insert_context_kv, DSparkDeepseekV4ForCausalLM, __init__, set_moe_parameters, touching `_insert_context_kv, DSparkDeepseekV4ForCausalLM, __init__`; `vllm/models/deepseek_v4/common/eplb_util.py` modified +0/-11 (11 lines); hunks: -7,17 +7,6; symbols: dspark_draft_supports_eplb, collect_moe_layers, touching `dspark_draft_supports_eplb, collect_moe_layers`; `vllm/models/deepseek_v4/nvidia/dspark.py` modified +2/-1 (3 lines); hunks: -524,6 +524,8 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; -539,7 +541,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: load_weights, touching `load_weights`.
- Code diff details:
  - `tests/models/test_deepseek_v4_mega_moe.py` modified +122/-48 (170 lines); hunks: -23,6 +23,9; -323,48 +326,107 @@ def test_deepseek_v4_pwal_hook_finalizes_mhc_broadcast():; symbols: test_deepseek_v4_pwal_hook_finalizes_mhc_broadcast, v4_dspark_config, dspark_draft_config, test_dspark_draft_registers_mixture_of_experts
  - `vllm/models/deepseek_v41/nvidia/dspark.py` modified +18/-2 (20 lines); hunks: -50,12 +50,15; -299,7 +302,7 @@ def _insert_context_kv(; symbols: _insert_context_kv, DSparkDeepseekV4ForCausalLM, __init__, set_moe_parameters
  - `vllm/models/deepseek_v4/common/eplb_util.py` modified +0/-11 (11 lines); hunks: -7,17 +7,6; symbols: dspark_draft_supports_eplb, collect_moe_layers
  - `vllm/models/deepseek_v4/nvidia/dspark.py` modified +2/-1 (3 lines); hunks: -524,6 +524,8 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; -539,7 +541,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: load_weights
  - `vllm/models/deepseek_v41/amd/dspark.py` modified +1/-2 (3 lines); hunks: -419,8 +419,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: load_weights
- Key code excerpts:

```diff
diff -- tests/models/test_deepseek_v4_mega_moe.py
@@ -23,6 +23,9 @@
+from vllm.models.deepseek_v41.nvidia.dspark import (
+    DSparkDeepseekV4ForCausalLM as DSparkDeepseekV41ForCausalLM,
+)
@@ -323,48 +326,107 @@ def test_deepseek_v4_pwal_hook_finalizes_mhc_broadcast():
-@pytest.fixture
-def v4_dspark_config(dist_init):
diff -- vllm/models/deepseek_v41/nvidia/dspark.py
@@ -50,12 +50,15 @@
+from vllm.models.deepseek_v4.common.eplb_util import collect_moe_layers
+    DeepseekV4MixtureOfExperts,
+    DeepseekV4MoE,
@@ -299,7 +302,7 @@ def _insert_context_kv(
-class DSparkDeepseekV4ForCausalLM(nn.Module):
+class DSparkDeepseekV4ForCausalLM(nn.Module, DeepseekV4MixtureOfExperts):
diff -- vllm/models/deepseek_v4/common/eplb_util.py
@@ -7,17 +7,6 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_deepseek_v4_mega_moe.py` modified +122/-48
  - runtime: `vllm/models/deepseek_v41/nvidia/dspark.py` modified +18/-2; `vllm/models/deepseek_v4/common/eplb_util.py` modified +0/-11; `vllm/models/deepseek_v4/nvidia/dspark.py` modified +2/-1; `vllm/models/deepseek_v41/amd/dspark.py` modified +1/-2
- Risk and verification: The selected diff files include tests in `tests/models/test_deepseek_v4_mega_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #64827 - [DeepSeek-V4] Warm the DeepGEMM kernels DeepSeek-V4/V4.1 JIT-compile at runtime

- Link: https://github.com/vllm-project/vllm/pull/64827
- Status/date: merged / 2026-11-14
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v4/nvidia/model.py`, `vllm/models/deepseek_v41/nvidia/model.py`; associated commits `b11ae058d622`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +606/-15, 748 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v4/nvidia/model.py` modified +22/-3 (25 lines); hunks: -683,18 +683,37 @@ def __init__(; symbols: __init__, touching `__init__`; `vllm/models/deepseek_v41/nvidia/model.py` modified +18/-1 (19 lines); hunks: -397,12 +397,29 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/models/deepseek_v4/nvidia/model.py` modified +22/-3 (25 lines); hunks: -683,18 +683,37 @@ def __init__(; symbols: __init__
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +18/-1 (19 lines); hunks: -397,12 +397,29 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v4/nvidia/model.py
@@ -683,18 +683,37 @@ def __init__(
+            from vllm.model_executor.kernels.mhc.warmup import (
+                HC_PRENORM_GEMM_KERNEL,
+                compute_mhc_num_splits,
+            )
+            include_broadcast_splits = (
+                get_pp_group().is_first_rank and extract_layer_index(prefix) == 0
diff -- vllm/models/deepseek_v41/nvidia/model.py
@@ -397,12 +397,29 @@ def __init__(
-            from vllm.model_executor.kernels.mhc.warmup import MHC_PRE_NORM_KERNEL
+            from vllm.model_executor.kernels.mhc.warmup import (
+                HC_PRENORM_GEMM_KERNEL,
+                MHC_PRE_NORM_KERNEL,
+                compute_mhc_pre_num_splits,
+            )
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v4/nvidia/model.py` modified +22/-3; `vllm/models/deepseek_v41/nvidia/model.py` modified +18/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v4/nvidia/model.py`, `vllm/models/deepseek_v41/nvidia/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #67377 - [Perf][ROCm][DSv4.1] DeepSeek-V4.1-Flash: dense MXFP8 GEMMs and wo_a on AITER's tuned FlyDSL kernels, and a faster MXFP8 activation quant (MI355X)

- Link: https://github.com/vllm-project/vllm/pull/67377
- Status/date: merged / 2026-11-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_dsv41_mono_numerics.py`, `vllm/models/deepseek_v41/amd/mono_decode.py`; associated commits `9d8c9806617e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +286/-24, 560 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/mono_decode.py` modified +12/-0 (12 lines); hunks: -279,6 +279,16 @@ def _copy_942_at_load(layer: "DeepseekV4DecoderLayer", ffn_...; -389,6 +399,8 @@ def create(; symbols: _copy_942_at_load, _keep_row_major_at_load, _compute_units, create, touching `_copy_942_at_load, _keep_row_major_at_load, _compute_units`; `tests/models/test_dsv41_mono_numerics.py` modified +4/-0 (4 lines); hunks: -355,6 +355,10 @@ def _check_layers(rank: int, tp: int, device) -> None:; symbols: _check_layers, f32, touching `_check_layers, f32`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/mono_decode.py` modified +12/-0 (12 lines); hunks: -279,6 +279,16 @@ def _copy_942_at_load(layer: "DeepseekV4DecoderLayer", ffn_...; -389,6 +399,8 @@ def create(; symbols: _copy_942_at_load, _keep_row_major_at_load, _compute_units, create
  - `tests/models/test_dsv41_mono_numerics.py` modified +4/-0 (4 lines); hunks: -355,6 +355,10 @@ def _check_layers(rank: int, tp: int, device) -> None:; symbols: _check_layers, f32
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/mono_decode.py
@@ -279,6 +279,16 @@ def _copy_942_at_load(layer: "DeepseekV4DecoderLayer", ffn_only: bool) -> None:
+def _keep_row_major_at_load(layer: "DeepseekV4DecoderLayer", ffn_only: bool) -> None:
+    """gfx950: the kernels read these linears' weights row-major, so their kernel
+    keeps them and preshuffles a copy for AITER's GEMMs."""
+    sh = layer.ffn.shared_experts
+    assert sh is not None
+    attn = [] if ffn_only else [getattr(layer.attn, n) for n in ATTN_LINEARS_942]
diff -- tests/models/test_dsv41_mono_numerics.py
@@ -355,6 +355,10 @@ def _check_layers(rank: int, tp: int, device) -> None:
+    # The flag the model sets at load (mono_decode._keep_row_major_at_load): the
+    # kernels read the shared expert row-major, not preshuffled for AITER.
+    for lin in (moe.shared_experts.gate_up_proj, moe.shared_experts.down_proj):
+        lin.keep_row_major_weight = True
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/mono_decode.py` modified +12/-0
  - tests: `tests/models/test_dsv41_mono_numerics.py` modified +4/-0
- Risk and verification: The selected diff files include tests in `tests/models/test_dsv41_mono_numerics.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65992 - [ROCm][DSv4.1][Perf] Run the fused mHC seams as AITER's single-launch HIP Mega-MHC

- Link: https://github.com/vllm-project/vllm/pull/65992
- Status/date: merged / 2026-11-15
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/amd/mhc.py`, `vllm/models/deepseek_v41/amd/model.py`; associated commits `9fbe012bd78b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +870/-23, 1115 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/model.py` modified +30/-0 (30 lines); hunks: -10,6 +10,7; -55,6 +56,7; symbols: __init__, process_weights_after_loading, _hc_collapse, forward, touching `__init__, process_weights_after_loading, _hc_collapse`; `vllm/model_executor/layers/mhc.py` modified +20/-3 (23 lines); hunks: -317,7 +317,9 @@ class MHCPreDelayedOp(CustomOp):; -361,6 +363,7 @@ def forward_cuda(; symbols: MHCPreDelayedOp, forward_cuda, forward_hip, forward_native, touching `MHCPreDelayedOp, forward_cuda, forward_hip`; `vllm/models/deepseek_v41/amd/mhc.py` modified +20/-0 (20 lines); hunks: -4,6 +4,7; -39,6 +40,22 @@ def __init__(self) -> None:; symbols: __init__, prepare_mega_mhc, fork, mhc_pre_delayed_overlap, touching `__init__, prepare_mega_mhc, fork`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/model.py` modified +30/-0 (30 lines); hunks: -10,6 +10,7; -55,6 +56,7; symbols: __init__, process_weights_after_loading, _hc_collapse, forward
  - `vllm/model_executor/layers/mhc.py` modified +20/-3 (23 lines); hunks: -317,7 +317,9 @@ class MHCPreDelayedOp(CustomOp):; -361,6 +363,7 @@ def forward_cuda(; symbols: MHCPreDelayedOp, forward_cuda, forward_hip, forward_native
  - `vllm/models/deepseek_v41/amd/mhc.py` modified +20/-0 (20 lines); hunks: -4,6 +4,7; -39,6 +40,22 @@ def __init__(self) -> None:; symbols: __init__, prepare_mega_mhc, fork, mhc_pre_delayed_overlap
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/model.py
@@ -10,6 +10,7 @@
+from vllm._aiter_ops import rocm_aiter_ops
@@ -55,6 +56,7 @@
+from vllm.model_executor.utils import refill_derived
@@ -304,6 +306,17 @@ def __init__(
+        # Mega-MHC runs those seams in one launch from packed copies of the fn
+        # weights. Its scratch is per stream and must exist before capture,
diff -- vllm/model_executor/layers/mhc.py
@@ -317,7 +317,9 @@ class MHCPreDelayedOp(CustomOp):
-    no post is requested.
+    no post is requested. `fn_packed`, `fn` packed by
+    `rocm_aiter_ops.mega_mhc_pack_fn`, runs the fused ROCm seam as one
+    Mega-MHC launch; other paths ignore it.
@@ -361,6 +363,7 @@ def forward_cuda(
+        fn_packed: torch.Tensor | None = None,
diff -- vllm/models/deepseek_v41/amd/mhc.py
@@ -4,6 +4,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/model.py` modified +30/-0; `vllm/model_executor/layers/mhc.py` modified +20/-3; `vllm/models/deepseek_v41/amd/mhc.py` modified +20/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/amd/model.py`, `vllm/model_executor/layers/mhc.py`, `vllm/models/deepseek_v41/amd/mhc.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #65926 - [Bugfix][DSv4.1] Use int64 row offsets in the K-cache gather kernels

- Link: https://github.com/vllm-project/vllm/pull/65926
- Status/date: merged / 2026-11-15
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/common/ops/cache_utils.py`; associated commits `dadf740edf4e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +61/-3, 120 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +6/-3 (9 lines); hunks: -237,6 +237,7 @@ def _dequantize_and_gather_k_kernel(; -268,7 +269,7 @@ def _dequantize_and_gather_k_kernel(; symbols: _dequantize_and_gather_k_kernel, _dequantize_and_gather_k_one_pass_kernel, _dequantize_and_gather_k_mxfp8_kernel, touching `_dequantize_and_gather_k_kernel, _dequantize_and_gather_k_one_pass_kernel, _dequantize_and_gather_k_mxfp8_kernel`.
- Code diff details:
  - `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +6/-3 (9 lines); hunks: -237,6 +237,7 @@ def _dequantize_and_gather_k_kernel(; -268,7 +269,7 @@ def _dequantize_and_gather_k_kernel(; symbols: _dequantize_and_gather_k_kernel, _dequantize_and_gather_k_one_pass_kernel, _dequantize_and_gather_k_mxfp8_kernel
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/common/ops/cache_utils.py
@@ -237,6 +237,7 @@ def _dequantize_and_gather_k_kernel(
+    out_row_ptr = out_ptr + batch_idx.to(tl.int64) * out_stride0
@@ -268,7 +269,7 @@ def _dequantize_and_gather_k_kernel(
-        output_row_ptr = out_ptr + batch_idx * out_stride0 + (offset + i) * out_stride1
+        output_row_ptr = out_row_ptr + (offset + i) * out_stride1
@@ -356,6 +357,7 @@ def _dequantize_and_gather_k_one_pass_kernel(
+    out_row_ptr = out_ptr + batch_idx.to(tl.int64) * out_stride0
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/common/ops/cache_utils.py` modified +6/-3
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/common/ops/cache_utils.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #66842 - [ROCm][DeepSeek-V4.1] Enable eager prefill context parallel for DeepSeek-V4.1-Flash

- Link: https://github.com/vllm-project/vllm/pull/66842
- Status/date: merged / 2026-11-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v41_pcp.py`, `vllm/models/deepseek_v41/amd/model.py`, `vllm/models/deepseek_v41/amd/rocm.py`, `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py`; associated commits `71c3541492cf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +155/-12, 292 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_deepseek_v41_pcp.py` modified +72/-4 (76 lines); hunks: -9,6 +9,8; -156,14 +158,16 @@ def test_replay_kv_publishes_all_pcp_owners(pcp_size, monk...; symbols: test_replay_kv_publishes_all_pcp_owners, test_pcp_gathers_routing_ids_once_after_local_input_preparation, touching `test_replay_kv_publishes_all_pcp_owners, test_pcp_gathers_routing_ids_once_after_local_input_preparation`; `vllm/models/deepseek_v41/amd/model.py` modified +31/-4 (35 lines); hunks: -13,6 +13,7; -171,10 +172,6 @@ def __init__(; symbols: __init__, _select_dsv4_attn_cls, _validate_pcp_config, _use_sequence_parallel, touching `__init__, _select_dsv4_attn_cls, _validate_pcp_config`; `vllm/models/deepseek_v41/amd/rocm.py` modified +26/-2 (28 lines); hunks: -541,6 +541,10 @@ class DeepseekV41ROCMAiterMLASparseBackend(DeepseekV4Sparse...; -555,6 +559,10 @@ def get_builder_cls() -> type[DeepseekV41ROCMAiterMLASparse...; symbols: DeepseekV41ROCMAiterMLASparseBackend, supports_pcp, get_name, get_builder_cls, touching `DeepseekV41ROCMAiterMLASparseBackend, supports_pcp, get_name`; `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py` modified +8/-2 (10 lines); hunks: -176,8 +176,14 @@ def _fused_save_compress_norm_kernel(; symbols: _fused_save_compress_norm_kernel, touching `_fused_save_compress_norm_kernel`.
- Code diff details:
  - `tests/models/test_deepseek_v41_pcp.py` modified +72/-4 (76 lines); hunks: -9,6 +9,8; -156,14 +158,16 @@ def test_replay_kv_publishes_all_pcp_owners(pcp_size, monk...; symbols: test_replay_kv_publishes_all_pcp_owners, test_pcp_gathers_routing_ids_once_after_local_input_preparation
  - `vllm/models/deepseek_v41/amd/model.py` modified +31/-4 (35 lines); hunks: -13,6 +13,7; -171,10 +172,6 @@ def __init__(; symbols: __init__, _select_dsv4_attn_cls, _validate_pcp_config, _use_sequence_parallel
  - `vllm/models/deepseek_v41/amd/rocm.py` modified +26/-2 (28 lines); hunks: -541,6 +541,10 @@ class DeepseekV41ROCMAiterMLASparseBackend(DeepseekV4Sparse...; -555,6 +559,10 @@ def get_builder_cls() -> type[DeepseekV41ROCMAiterMLASparse...; symbols: DeepseekV41ROCMAiterMLASparseBackend, supports_pcp, get_name, get_builder_cls
  - `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py` modified +8/-2 (10 lines); hunks: -176,8 +176,14 @@ def _fused_save_compress_norm_kernel(; symbols: _fused_save_compress_norm_kernel
- Key code excerpts:

```diff
diff -- tests/models/test_deepseek_v41_pcp.py
@@ -9,6 +9,8 @@
+from vllm.models.deepseek_v41.amd import model as amd_model_module
+from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterMLAAttention
@@ -156,14 +158,16 @@ def test_replay_kv_publishes_all_pcp_owners(pcp_size, monkeypatch):
+@pytest.mark.parametrize("model_module", [model_module, amd_model_module])
-    pcp_size, use_ep, use_sp, monkeypatch
+    model_module, pcp_size, use_ep, use_sp, monkeypatch
diff -- vllm/models/deepseek_v41/amd/model.py
@@ -13,6 +13,7 @@
+    get_pcp_group,
@@ -171,10 +172,6 @@ def __init__(
-    if vllm_config.parallel_config.prefill_context_parallel_size > 1:
-        raise NotImplementedError(
-            "DeepSeek-V4.1 PCP currently supports NVIDIA CUDA only."
-        )
diff -- vllm/models/deepseek_v41/amd/rocm.py
@@ -541,6 +541,10 @@ class DeepseekV41ROCMAiterMLASparseBackend(DeepseekV4SparseMLABackend):
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_deepseek_v41_pcp.py` modified +72/-4
  - runtime: `vllm/models/deepseek_v41/amd/model.py` modified +31/-4; `vllm/models/deepseek_v41/amd/rocm.py` modified +26/-2; `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py` modified +8/-2
- Risk and verification: The selected diff files include tests in `tests/models/test_deepseek_v41_pcp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #67805 - [ROCm][Perf][DSv4.1] Sort Engram host lookups by table offset on MI355X

- Link: https://github.com/vllm-project/vllm/pull/67805
- Status/date: merged / 2026-11-15
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/common/engram.py`; associated commits `207d6e6f9a66`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +4/-0, 11 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/common/engram.py` modified +4/-0 (4 lines); hunks: -83,6 +83,10 @@ def _engram_lookup_thresholds(device: torch.device) -> tuple[...; symbols: _engram_lookup_thresholds, touching `_engram_lookup_thresholds`.
- Code diff details:
  - `vllm/models/deepseek_v41/common/engram.py` modified +4/-0 (4 lines); hunks: -83,6 +83,10 @@ def _engram_lookup_thresholds(device: torch.device) -> tuple[...; symbols: _engram_lookup_thresholds
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/common/engram.py
@@ -83,6 +83,10 @@ def _engram_lookup_thresholds(device: torch.device) -> tuple[int | None, int | N
+    if current_platform.is_rocm():
+        # Measured on MI355X with a 94 GiB table: unsorted lookups from 49K rows
+        # take 4x longer than sorted ones; never inline.
+        return 32768, None
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/common/engram.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/common/engram.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #67586 - [ROCm][Docs] Add DeepSeek-V4.1-Flash MI300X AgentX preset

- Link: https://github.com/vllm-project/vllm/pull/67586
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; associated commits `3494bb041785`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +128/-1, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +128/-1 (129 lines).
- Code diff details:
  - `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +128/-1 (129 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +128/-1
- Risk and verification: The matched documentation or recipe is in `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #67853 - [ROCm][DSv4.1][Perf] Always use the unfolded layer-0 mHC entry on gfx942

- Link: https://github.com/vllm-project/vllm/pull/67853
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/amd/model.py`, `vllm/models/deepseek_v41/amd/mono_decode.py`; associated commits `4fdc79d89d97`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +85/-23, 144 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/model.py` modified +9/-15 (24 lines); hunks: -84,6 +84,7; -390,10 +391,9 @@ def forward(; symbols: forward, touching `forward`; `vllm/models/deepseek_v41/amd/mono_decode.py` modified +0/-8 (8 lines); hunks: -379,14 +379,6 @@ def __init__(; symbols: __init__, unfolded_entry, create, touching `__init__, unfolded_entry, create`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/model.py` modified +9/-15 (24 lines); hunks: -84,6 +84,7; -390,10 +391,9 @@ def forward(; symbols: forward
  - `vllm/models/deepseek_v41/amd/mono_decode.py` modified +0/-8 (8 lines); hunks: -379,14 +379,6 @@ def __init__(; symbols: __init__, unfolded_entry, create
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/model.py
@@ -84,6 +84,7 @@
+from vllm.platforms.rocm import on_gfx942
@@ -390,10 +391,9 @@ def forward(
-        # Layer 0's attention seam projects the 2-D embedding with the folded
-        # hc_attn_fn_broadcast instead of the 4-stream residual with hc_attn_fn.
-        # The fused kernel only takes the latter, so that seam keeps the
-        # separate attn_norm.
diff -- vllm/models/deepseek_v41/amd/mono_decode.py
@@ -379,14 +379,6 @@ def __init__(
-    @property
-    def unfolded_entry(self) -> bool:
-        """gfx942: when this whole first layer runs vLLM's path, its entry seam
-        projects the expanded residual with the unfolded hc_attn_fn, as K1
-        does, and not the embedding with the folded copy (model.py). The
-        folded form has no AITER kernel on gfx942."""
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/model.py` modified +9/-15; `vllm/models/deepseek_v41/amd/mono_decode.py` modified +0/-8
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/amd/model.py`, `vllm/models/deepseek_v41/amd/mono_decode.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #66497 - [Model][DSv4.1] DeepSeek-V4.1 on A100 (SM80) and H100 (SM90)

- Link: https://github.com/vllm-project/vllm/pull/66497
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/deepseek_v41/nvidia/conftest.py`, `tests/models/deepseek_v41/nvidia/specialized_decode/ampere/__init__.py`, `tests/models/deepseek_v41/nvidia/specialized_decode/ampere/reference.py`, `tests/models/deepseek_v41/nvidia/specialized_decode/ampere/test_all_gather.py`, `tests/models/deepseek_v41/nvidia/specialized_decode/ampere/test_all_reduce.py` and 53 files; associated commits `352dbd1db9f5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 56 files, +15394/-80, 16127 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/mhc.py` added +1760/-0 (1760 lines); hunks: -0,0 +1,1760; symbols: _asm, load_words, load_weights4, load_weights2, touching `_asm, load_words, load_weights4`; `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/sparse_mla.py` added +1126/-0 (1126 lines); hunks: -0,0 +1,1126; symbols: _finish_pair, _cos_sin_row, SparseMlaPartial, __init__, touching `_finish_pair, _cos_sin_row, SparseMlaPartial`; `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/all_reduce.py` added +855/-0 (855 lines); hunks: -0,0 +1,855; symbols: _asm, load_u64, load_fragment, store_fragment, touching `_asm, load_u64, load_fragment`; `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/gemv.py` added +739/-0 (739 lines); hunks: -0,0 +1,739; symbols: _asm, _words, copy_async_weights, copy_async_word, touching `_asm, _words, copy_async_weights`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/mhc.py` added +1760/-0 (1760 lines); hunks: -0,0 +1,1760; symbols: _asm, load_words, load_weights4, load_weights2
  - `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/sparse_mla.py` added +1126/-0 (1126 lines); hunks: -0,0 +1,1126; symbols: _finish_pair, _cos_sin_row, SparseMlaPartial, __init__
  - `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/all_reduce.py` added +855/-0 (855 lines); hunks: -0,0 +1,855; symbols: _asm, load_u64, load_fragment, store_fragment
  - `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/gemv.py` added +739/-0 (739 lines); hunks: -0,0 +1,739; symbols: _asm, _words, copy_async_weights, copy_async_word
  - `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/indexer.py` added +733/-0 (733 lines); hunks: -0,0 +1,733; symbols: init_ampere_all_gather, _scale_bytes, _reserve_profile_memory, _select
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/mhc.py
@@ -0,0 +1,1760 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""The mHC layer boundary of DeepSeek-V4.1 on SM80, in CuTe DSL.
+DeepSeek-V4.1 carries `hc = 4` residual streams per token (manifold
+hyper-connections, mHC). Every sublayer boundary does two things with them:
+1. **Post and collapse** (`reference.mhc_post_collapse`). The sublayer
diff -- vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/sparse_mla.py
@@ -0,0 +1,1126 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""DeepSeek-V4.1 sparse MLA on SM80 in CuTe DSL.
+Each query token attends with all its heads to its own list of keys: the
+window keys (528-byte MXFP8 records named by SWA slots) followed by the
+compressed keys its indexer selected (288-byte NVFP4 records named by
diff -- vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/all_reduce.py
@@ -0,0 +1,855 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/mhc.py` added +1760/-0; `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/sparse_mla.py` added +1126/-0; `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/all_reduce.py` added +855/-0; `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/gemv.py` added +739/-0; `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/indexer.py` added +733/-0; `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/mqa_logits.py` added +698/-0
  - tests: `tests/models/deepseek_v41/nvidia/specialized_decode/ampere/test_kernels.py` added +607/-0
- Risk and verification: The selected diff files include tests in `tests/models/deepseek_v41/nvidia/specialized_decode/ampere/test_kernels.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #68005 - [Bugfix][DSv4.1] Import the SM80/SM90 metadata builders lazily

- Link: https://github.com/vllm-project/vllm/pull/68005
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/deepseek_v41/nvidia/specialized_decode/test_metadata_graph_state.py`, `vllm/models/deepseek_v41/nvidia/specialized_decode/runtime/metadata_graphs.py`; associated commits `fa6c77f5954e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +34/-25, 93 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/specialized_decode/runtime/metadata_graphs.py` modified +32/-23 (55 lines); hunks: -17,6 +17,7; -43,30 +44,38; symbols: _recordable_builders, can_record, touching `_recordable_builders, can_record`; `tests/models/deepseek_v41/nvidia/specialized_decode/test_metadata_graph_state.py` modified +2/-2 (4 lines); hunks: -22,7 +22,7; -74,4 +74,4 @@ def test_other_deployments_build_eagerly(monkeypatch, config):; symbols: test_other_deployments_build_eagerly, test_sm80_and_sm90_builders_are_recordable, touching `test_other_deployments_build_eagerly, test_sm80_and_sm90_builders_are_recordable`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/specialized_decode/runtime/metadata_graphs.py` modified +32/-23 (55 lines); hunks: -17,6 +17,7; -43,30 +44,38; symbols: _recordable_builders, can_record
  - `tests/models/deepseek_v41/nvidia/specialized_decode/test_metadata_graph_state.py` modified +2/-2 (4 lines); hunks: -22,7 +22,7; -74,4 +74,4 @@ def test_other_deployments_build_eagerly(monkeypatch, config):; symbols: test_other_deployments_build_eagerly, test_sm80_and_sm90_builders_are_recordable
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/specialized_decode/runtime/metadata_graphs.py
@@ -17,6 +17,7 @@
+from functools import cache
@@ -43,30 +44,38 @@
-from ..ampere.attention import AmpereSWAMetadataBuilder
-from ..ampere.indexer_metadata import AmpereIndexerMetadataBuilder
-from ..hopper.attention import HopperSWAMetadataBuilder
-from ..hopper.indexer_metadata import HopperIndexerMetadataBuilder
diff -- tests/models/deepseek_v41/nvidia/specialized_decode/test_metadata_graph_state.py
@@ -22,7 +22,7 @@
-    _RECORDABLE_BUILDERS,
+    _recordable_builders,
@@ -74,4 +74,4 @@ def test_other_deployments_build_eagerly(monkeypatch, config):
-    assert backend.get_builder_cls() in _RECORDABLE_BUILDERS
+    assert backend.get_builder_cls() in _recordable_builders()
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/specialized_decode/runtime/metadata_graphs.py` modified +32/-23
  - tests: `tests/models/deepseek_v41/nvidia/specialized_decode/test_metadata_graph_state.py` modified +2/-2
- Risk and verification: The selected diff files include tests in `tests/models/deepseek_v41/nvidia/specialized_decode/test_metadata_graph_state.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65656 - [Perf][DSV4.1] Accelerate candidate prefill and decode with CuTe

- Link: https://github.com/vllm-project/vllm/pull/65656
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/deepseek_v41/nvidia/test_candidate_indexer.py`, `vllm/models/deepseek_v41/attention.py`, `vllm/models/deepseek_v41/nvidia/ops/candidate_indexer.py`, `vllm/models/deepseek_v41/nvidia/ops/candidate_paged_logits.py`; associated commits `dbcaf2dfb203`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +1538/-24, 1660 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/ops/candidate_paged_logits.py` added +550/-0 (550 lines); hunks: -0,0 +1,550; symbols: CandidatePagePlanKernel, kernel, device_kernel, entry, touching `CandidatePagePlanKernel, kernel, device_kernel`; `vllm/models/deepseek_v41/nvidia/ops/candidate_indexer.py` added +415/-0 (415 lines); hunks: -0,0 +1,415; symbols: CandidateRowsKernel, kernel, device_kernel, entry, touching `CandidateRowsKernel, kernel, device_kernel`; `tests/models/deepseek_v41/nvidia/test_candidate_indexer.py` added +88/-0 (88 lines); hunks: -0,0 +1,88; symbols: test_candidate_indexer_default_respects_support_and_override, test_candidate_indexer_microbatching_respects_model_runner_validation, touching `test_candidate_indexer_default_respects_support_and_override, test_candidate_indexer_microbatching_respects_model_runner_validation`; `vllm/models/deepseek_v41/attention.py` modified +34/-4 (38 lines); hunks: -43,6 +43,9; -1316,6 +1319,7 @@ def __init__(; symbols: __init__, get_kv_cache_config, get_attn_backend, touching `__init__, get_kv_cache_config, get_attn_backend`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/ops/candidate_paged_logits.py` added +550/-0 (550 lines); hunks: -0,0 +1,550; symbols: CandidatePagePlanKernel, kernel, device_kernel, entry
  - `vllm/models/deepseek_v41/nvidia/ops/candidate_indexer.py` added +415/-0 (415 lines); hunks: -0,0 +1,415; symbols: CandidateRowsKernel, kernel, device_kernel, entry
  - `tests/models/deepseek_v41/nvidia/test_candidate_indexer.py` added +88/-0 (88 lines); hunks: -0,0 +1,88; symbols: test_candidate_indexer_default_respects_support_and_override, test_candidate_indexer_microbatching_respects_model_runner_validation
  - `vllm/models/deepseek_v41/attention.py` modified +34/-4 (38 lines); hunks: -43,6 +43,9; -1316,6 +1319,7 @@ def __init__(; symbols: __init__, get_kv_cache_config, get_attn_backend
  - `vllm/config/attention.py` modified +10/-13 (23 lines); hunks: -120,18 +120,14 @@ class AttentionConfig:; -141,7 +137,8 @@ class AttentionConfig:; symbols: AttentionConfig, GPU
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/ops/candidate_paged_logits.py
@@ -0,0 +1,550 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""FP8 indexer scores over DSV4.1's candidate blocks."""
+from dataclasses import dataclass
+from typing import Any
+import cutlass
diff -- vllm/models/deepseek_v41/nvidia/ops/candidate_indexer.py
@@ -0,0 +1,415 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""DSV4.1 candidate-only prefill and decode over the paged indexer cache."""
+from dataclasses import dataclass, fields
+from typing import Any
+import cutlass
diff -- tests/models/deepseek_v41/nvidia/test_candidate_indexer.py
@@ -0,0 +1,88 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/ops/candidate_paged_logits.py` added +550/-0; `vllm/models/deepseek_v41/nvidia/ops/candidate_indexer.py` added +415/-0; `vllm/models/deepseek_v41/attention.py` modified +34/-4; `vllm/config/attention.py` modified +10/-13
  - tests: `tests/models/deepseek_v41/nvidia/test_candidate_indexer.py` added +88/-0
- Risk and verification: The selected diff files include tests in `tests/models/deepseek_v41/nvidia/test_candidate_indexer.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #68109 - [Recipe] Make the DeepSeek-V4.1-Flash and Kimi-K3 AgentX presets opt-in

- Link: https://github.com/vllm-project/vllm/pull/68109
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; associated commits `bf5567a306ac`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 2 files, +2/-10, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +1/-6 (7 lines).
- Code diff details:
  - `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +1/-6 (7 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +1/-6
- Risk and verification: The matched documentation or recipe is in `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #67896 - [Bugfix] Avoid read-only NumPy warnings in DeepSeek-V4.1/v41 image prepro

- Link: https://github.com/vllm-project/vllm/pull/67896
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v4/common/mm_preprocess.py`, `vllm/models/deepseek_v41/common/mm_preprocess.py`; associated commits `26acafd3a5aa`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +14/-16, 48 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v4/common/mm_preprocess.py` modified +7/-8 (15 lines); hunks: -194,16 +194,15 @@ def load_image(; symbols: load_image, touching `load_image`; `vllm/models/deepseek_v41/common/mm_preprocess.py` modified +7/-8 (15 lines); hunks: -168,16 +168,15 @@ def load_image(; symbols: load_image, touching `load_image`.
- Code diff details:
  - `vllm/models/deepseek_v4/common/mm_preprocess.py` modified +7/-8 (15 lines); hunks: -194,16 +194,15 @@ def load_image(; symbols: load_image
  - `vllm/models/deepseek_v41/common/mm_preprocess.py` modified +7/-8 (15 lines); hunks: -168,16 +168,15 @@ def load_image(; symbols: load_image
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v4/common/mm_preprocess.py
@@ -194,16 +194,15 @@ def load_image(
-    if do_normalize:
-        x = torch.from_numpy(_NORMALIZE_LUT[pixels]).view(torch.bfloat16)
-    else:
-        x = torch.from_numpy(pixels)
-    patches = (
-        x.permute(2, 0, 1)
diff -- vllm/models/deepseek_v41/common/mm_preprocess.py
@@ -168,16 +168,15 @@ def load_image(
-    if do_normalize:
-        x = torch.from_numpy(_NORMALIZE_LUT[pixels]).view(torch.bfloat16)
-    else:
-        x = torch.from_numpy(pixels)
-    patches = (
-        x.permute(2, 0, 1)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v4/common/mm_preprocess.py` modified +7/-8; `vllm/models/deepseek_v41/common/mm_preprocess.py` modified +7/-8
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v4/common/mm_preprocess.py`, `vllm/models/deepseek_v41/common/mm_preprocess.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #67540 - [ROCm][Perf][DSv4.1] Mono decode at tensor parallel size 8 on gfx942

- Link: https://github.com/vllm-project/vllm/pull/67540
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/kernels/models/amd/test_dsv41_mono_gfx942.py`, `tests/models/test_dsv41_mono_layers.py`, `tests/models/test_dsv41_mono_numerics.py`, `vllm/models/deepseek_v41/amd/mono/runner.py`, `vllm/models/deepseek_v41/amd/mono/stages/moe.py` and 7 files; associated commits `b1a26ea58f14`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +100/-49, 316 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/kernels/models/amd/test_dsv41_mono_gfx942.py` modified +27/-14 (41 lines); hunks: -478,11 +478,18 @@ def test_moe_up_gate_matches_float64():; -522,26 +529,32 @@ def launch(; symbols: test_moe_up_gate_matches_float64, _build_down, kern, launch, touching `test_moe_up_gate_matches_float64, _build_down, kern`; `vllm/models/deepseek_v41/amd/mono/weights942.py` modified +19/-10 (29 lines); hunks: -145,17 +145,22 @@ def fp4_tile_major(w: torch.Tensor) -> torch.Tensor:; -180,17 +185,21 @@ def fp4_lane_major(w: torch.Tensor) -> torch.Tensor:; symbols: fp4_tile_major, fp4_lane_major, touching `fp4_tile_major, fp4_lane_major`; `tests/models/test_dsv41_mono_numerics.py` modified +13/-10 (23 lines); hunks: -11,7 +11,7; -681,8 +681,8 @@ def _mono_replay_942(monkeypatch, tp_size, pp_size, rank, di...; symbols: _mono_replay_942, _replay_942, launch, touching `_mono_replay_942, _replay_942, launch`; `vllm/models/deepseek_v41/amd/mono_decode.py` modified +14/-7 (21 lines); hunks: -43,6 +43,7; -70,9 +71,15; symbols: _routed_inter_942, process_weights_after_loading, _create, _weights_942, touching `_routed_inter_942, process_weights_after_loading, _create`.
- Code diff details:
  - `tests/kernels/models/amd/test_dsv41_mono_gfx942.py` modified +27/-14 (41 lines); hunks: -478,11 +478,18 @@ def test_moe_up_gate_matches_float64():; -522,26 +529,32 @@ def launch(; symbols: test_moe_up_gate_matches_float64, _build_down, kern, launch
  - `vllm/models/deepseek_v41/amd/mono/weights942.py` modified +19/-10 (29 lines); hunks: -145,17 +145,22 @@ def fp4_tile_major(w: torch.Tensor) -> torch.Tensor:; -180,17 +185,21 @@ def fp4_lane_major(w: torch.Tensor) -> torch.Tensor:; symbols: fp4_tile_major, fp4_lane_major
  - `tests/models/test_dsv41_mono_numerics.py` modified +13/-10 (23 lines); hunks: -11,7 +11,7; -681,8 +681,8 @@ def _mono_replay_942(monkeypatch, tp_size, pp_size, rank, di...; symbols: _mono_replay_942, _replay_942, launch
  - `vllm/models/deepseek_v41/amd/mono_decode.py` modified +14/-7 (21 lines); hunks: -43,6 +43,7; -70,9 +71,15; symbols: _routed_inter_942, process_weights_after_loading, _create, _weights_942
  - `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +15/-1 (16 lines); hunks: -1476,7 +1476,8 @@ def down_weights_942(c, e, task):; -1503,6 +1504,19 @@ def down_weights_942(c, e, task):; symbols: down_weights_942
- Key code excerpts:

```diff
diff -- tests/kernels/models/amd/test_dsv41_mono_gfx942.py
@@ -478,11 +478,18 @@ def test_moe_up_gate_matches_float64():
-def _build_down(s, experts):
-    d = SimpleNamespace(inter_real=576, inter=640, mid_words=160)
+def _build_down(s, experts, inter_real):
+    inter = -(-inter_real // 128) * 128
+    d = SimpleNamespace(inter_real=inter_real, inter=inter, mid_words=inter // 4)
-    @flyc.kernel(name=f"test_down942_{s}", known_block_size=[THREADS, 1, 1])
diff -- vllm/models/deepseek_v41/amd/mono/weights942.py
@@ -145,17 +145,22 @@ def fp4_tile_major(w: torch.Tensor) -> torch.Tensor:
-    A last 32-byte step (two K blocks, the 576-wide w2 rows) is stored the
-    same way with 8 bytes a lane, 512 contiguous bytes."""
+    A last 32-byte step (two K blocks, the 576-wide w2 rows at TP4) is stored
+    the same way with 8 bytes a lane, 512 contiguous bytes. A last 16-byte
+    step (one K block, the 288-wide w2 rows at TP8) is stored with 4 bytes a
+    lane, 256 contiguous bytes."""
diff -- tests/models/test_dsv41_mono_numerics.py
@@ -11,7 +11,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/kernels/models/amd/test_dsv41_mono_gfx942.py` modified +27/-14; `tests/models/test_dsv41_mono_numerics.py` modified +13/-10; `tests/models/test_dsv41_mono_layers.py` modified +9/-4
  - runtime: `vllm/models/deepseek_v41/amd/mono/weights942.py` modified +19/-10; `vllm/models/deepseek_v41/amd/mono_decode.py` modified +14/-7; `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +15/-1; `vllm/models/deepseek_v41/amd/mono/runner.py` modified +3/-3
- Risk and verification: The selected diff files include tests in `tests/kernels/models/amd/test_dsv41_mono_gfx942.py`, `tests/models/test_dsv41_mono_numerics.py`, `tests/models/test_dsv41_mono_layers.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65595 - [ROCm][DSv4.1] Share Engram host tables across DP ranks with HIP VMM

- Link: https://github.com/vllm-project/vllm/pull/65595
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/amd/ops/engram_host_table.py`, `vllm/models/deepseek_v41/common/engram.py`; associated commits `bd455e1f91af`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +510/-26, 638 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/ops/engram_host_table.py` added +421/-0 (421 lines); hunks: -0,0 +1,421; symbols: _Location, _AllocationProp, _AccessDesc, ExportedHostTable, touching `_Location, _AllocationProp, _AccessDesc`; `vllm/models/deepseek_v41/common/engram.py` modified +12/-3 (15 lines); hunks: -837,7 +837,8 @@ def _allow_any_numa_node(address: int, num_bytes: int) -> None:; -862,7 +863,11 @@ def split_table(table: torch.Tensor) -> tuple[torch.Tensor,...; symbols: _allow_any_numa_node, DPSharedEngramStorage, __init__, split_table, touching `_allow_any_numa_node, DPSharedEngramStorage, __init__`; `vllm/config/engram.py` modified +3/-2 (5 lines); hunks: -50,8 +50,9 @@ class EngramConfig:; symbols: EngramConfig, touching `EngramConfig`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/ops/engram_host_table.py` added +421/-0 (421 lines); hunks: -0,0 +1,421; symbols: _Location, _AllocationProp, _AccessDesc, ExportedHostTable
  - `vllm/models/deepseek_v41/common/engram.py` modified +12/-3 (15 lines); hunks: -837,7 +837,8 @@ def _allow_any_numa_node(address: int, num_bytes: int) -> None:; -862,7 +863,11 @@ def split_table(table: torch.Tensor) -> tuple[torch.Tensor,...; symbols: _allow_any_numa_node, DPSharedEngramStorage, __init__, split_table
  - `vllm/config/engram.py` modified +3/-2 (5 lines); hunks: -50,8 +50,9 @@ class EngramConfig:; symbols: EngramConfig
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/ops/engram_host_table.py
@@ -0,0 +1,421 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Engram host tables in HIP VMM host memory, shared across DP ranks by dmabuf FD.
+The ROCm counterpart of `nvidia/ops/engram_fabric_table.py`, enabled by
+VLLM_ROCM_ENGRAM_HIP_VMM. HIP cannot export host allocations as FABRIC handles,
+so rank 0 sends POSIX FDs to its peers over a unix socket. Placing a table this
diff -- vllm/models/deepseek_v41/common/engram.py
@@ -837,7 +837,8 @@ def _allow_any_numa_node(address: int, num_bytes: int) -> None:
-    cuMem where FABRIC handles work, else a registered /dev/shm mapping."""
+    cuMem where FABRIC handles work, opt-in HIP VMM host memory on ROCm, else a
+    registered /dev/shm mapping."""
@@ -862,7 +863,11 @@ def split_table(table: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
-        # The GPU maps cuMem host memory with 2M pages, /dev/shm with 64K pages.
+        elif current_platform.is_rocm():
diff -- vllm/config/engram.py
@@ -50,8 +50,9 @@ class EngramConfig:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/ops/engram_host_table.py` added +421/-0; `vllm/models/deepseek_v41/common/engram.py` modified +12/-3; `vllm/config/engram.py` modified +3/-2
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/amd/ops/engram_host_table.py`, `vllm/models/deepseek_v41/common/engram.py`, `vllm/config/engram.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #67906 - [ROCm][Perf][DSv4.1] Fuse the MXFP8 input quant of fused_wqa_wkv and the shared expert into their producers

- Link: https://github.com/vllm-project/vllm/pull/67906
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/kernels/models/amd/test_dsv41_mxfp8_input_fusion.py`, `vllm/models/deepseek_v4/amd/model.py`, `vllm/models/deepseek_v4/amd/silu_and_mul_mxfp8.py`, `vllm/models/deepseek_v41/amd/mhc.py`, `vllm/models/deepseek_v41/amd/model.py` and 6 files; associated commits `95be27ae635b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +538/-12, 746 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/kernels/models/amd/test_dsv41_mxfp8_input_fusion.py` added +112/-0 (112 lines); hunks: -0,0 +1,112; symbols: _on_cdna4, _assert_same_mxfp8, test_silu_and_mul_mxfp8_matches_act_then_quant, test_mhc_pre_delayed_mxfp8_matches_mega_mhc_seam, touching `_on_cdna4, _assert_same_mxfp8, test_silu_and_mul_mxfp8_matches_act_then_quant`; `vllm/models/deepseek_v4/amd/silu_and_mul_mxfp8.py` added +103/-0 (103 lines); hunks: -0,0 +1,103; symbols: _silu_and_mul_mxfp8_kernel, _config, silu_and_mul_mxfp8, touching `_silu_and_mul_mxfp8_kernel, _config, silu_and_mul_mxfp8`; `vllm/models/deepseek_v41/amd/mhc.py` modified +93/-0 (93 lines); hunks: -7,10 +7,14; -158,3 +162,92 @@ def mhc_pre_delayed_overlap(; symbols: mhc_pre_delayed_overlap, mhc_pre_delayed_mxfp8, touching `mhc_pre_delayed_overlap, mhc_pre_delayed_mxfp8`; `vllm/models/deepseek_v4/amd/model.py` modified +61/-2 (63 lines); hunks: -20,6 +20,12; -39,6 +45,10; symbols: attach_mxfp8_input, mxfp8_input, takes_rocm_mxfp8_input, DeepseekV4MLP, touching `attach_mxfp8_input, mxfp8_input, takes_rocm_mxfp8_input`.
- Code diff details:
  - `tests/kernels/models/amd/test_dsv41_mxfp8_input_fusion.py` added +112/-0 (112 lines); hunks: -0,0 +1,112; symbols: _on_cdna4, _assert_same_mxfp8, test_silu_and_mul_mxfp8_matches_act_then_quant, test_mhc_pre_delayed_mxfp8_matches_mega_mhc_seam
  - `vllm/models/deepseek_v4/amd/silu_and_mul_mxfp8.py` added +103/-0 (103 lines); hunks: -0,0 +1,103; symbols: _silu_and_mul_mxfp8_kernel, _config, silu_and_mul_mxfp8
  - `vllm/models/deepseek_v41/amd/mhc.py` modified +93/-0 (93 lines); hunks: -7,10 +7,14; -158,3 +162,92 @@ def mhc_pre_delayed_overlap(; symbols: mhc_pre_delayed_overlap, mhc_pre_delayed_mxfp8
  - `vllm/models/deepseek_v4/amd/model.py` modified +61/-2 (63 lines); hunks: -20,6 +20,12; -39,6 +45,10; symbols: attach_mxfp8_input, mxfp8_input, takes_rocm_mxfp8_input, DeepseekV4MLP
  - `vllm/models/deepseek_v41/amd/model.py` modified +35/-5 (40 lines); hunks: -68,11 +68,13; -337,6 +339,10 @@ def __init__(; symbols: __init__, process_weights_after_loading, forward
- Key code excerpts:

```diff
diff -- tests/kernels/models/amd/test_dsv41_mxfp8_input_fusion.py
@@ -0,0 +1,112 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""The MXFP8 producers that feed DeepSeek-V4.1's MXFP8 linears on gfx950
+instead of a separate `mxfp8_e4m3_quantize` launch: the Mega-MHC seam
+(`fused_wqa_wkv`, shared expert `gate_up_proj`) and the fused SiLU-and-mul
+(shared expert `down_proj`). Each must be bit-identical to the unfused path.
diff -- vllm/models/deepseek_v4/amd/silu_and_mul_mxfp8.py
@@ -0,0 +1,103 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""SiLU-and-mul (optionally clamped) fused with the MXFP8 quant of its output.
+On gfx950 the MXFP8 linear after the shared expert's activation quantizes the
+bf16 activation in a separate launch; this writes the e4m3 values and row-major
+`[M, D / 32]` E8M0 scales directly, bit-identical to `SiluAndMul` /
diff -- vllm/models/deepseek_v41/amd/mhc.py
@@ -7,10 +7,14 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/kernels/models/amd/test_dsv41_mxfp8_input_fusion.py` added +112/-0
  - runtime: `vllm/models/deepseek_v4/amd/silu_and_mul_mxfp8.py` added +103/-0; `vllm/models/deepseek_v41/amd/mhc.py` modified +93/-0; `vllm/models/deepseek_v4/amd/model.py` modified +61/-2; `vllm/models/deepseek_v41/amd/model.py` modified +35/-5; `vllm/models/deepseek_v41/amd/rocm.py` modified +6/-0
- Risk and verification: The selected diff files include tests in `tests/kernels/models/amd/test_dsv41_mxfp8_input_fusion.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #67936 - [ROCm][Bugfix][DSv4.1] Build the gfx942 top-512 extension from a copy in its build directory

- Link: https://github.com/vllm-project/vllm/pull/67936
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/kernels/models/amd/test_dsv41_gfx942_topk.py`, `vllm/models/deepseek_v41/amd/ops/topk.py`; associated commits `7643c43f5e2f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +23/-2, 65 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/ops/topk.py` modified +13/-2 (15 lines); hunks: -11,6 +11,7; -30,20 +31,30; symbols: _compile, touching `_compile`; `tests/kernels/models/amd/test_dsv41_gfx942_topk.py` modified +10/-0 (10 lines); hunks: -11,6 +11,7; -331,6 +332,15 @@ def test_select_candidates_matches_vllm(; symbols: test_select_candidates_matches_vllm, test_build_writes_nothing_beside_the_installed_source, test_failed_build_leaves_the_top_k_to_vllm, touching `test_select_candidates_matches_vllm, test_build_writes_nothing_beside_the_installed_source, test_failed_build_leaves_the_top_k_to_vllm`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/ops/topk.py` modified +13/-2 (15 lines); hunks: -11,6 +11,7; -30,20 +31,30; symbols: _compile
  - `tests/kernels/models/amd/test_dsv41_gfx942_topk.py` modified +10/-0 (10 lines); hunks: -11,6 +11,7; -331,6 +332,15 @@ def test_select_candidates_matches_vllm(; symbols: test_select_candidates_matches_vllm, test_build_writes_nothing_beside_the_installed_source, test_failed_build_leaves_the_top_k_to_vllm
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/ops/topk.py
@@ -11,6 +11,7 @@
+import shutil
@@ -30,20 +31,30 @@
+_NAME = "dsv41_topk942"
-    from torch.utils.cpp_extension import load
+    from torch.utils.cpp_extension import _get_build_directory, load
+    # hipify writes next to its input, and the installed tree can be read-only.
diff -- tests/kernels/models/amd/test_dsv41_gfx942_topk.py
@@ -11,6 +11,7 @@
+import os
@@ -331,6 +332,15 @@ def test_select_candidates_matches_vllm(
+def test_build_writes_nothing_beside_the_installed_source():
+    """The build writes nothing next to the installed topk512_gfx942.cu, which
+    a non-root server cannot write to."""
+    from vllm.models.deepseek_v41.amd.ops import topk
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/ops/topk.py` modified +13/-2
  - tests: `tests/kernels/models/amd/test_dsv41_gfx942_topk.py` modified +10/-0
- Risk and verification: The selected diff files include tests in `tests/kernels/models/amd/test_dsv41_gfx942_topk.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #68097 - [Perf] Optimize DeepSeek V4/V4.1 vision operations with Triton kernels

- Link: https://github.com/vllm-project/vllm/pull/68097
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v4_vl.py`, `vllm/models/deepseek_v4/common/ops/vision.py`, `vllm/models/deepseek_v4/common/vision.py`; associated commits `aaf5620d0965`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +275/-18, 343 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v4/common/ops/vision.py` added +184/-0 (184 lines); hunks: -0,0 +1,184; symbols: _square_kernel, _norm_scale_kernel, vision_rms_norm, apply_rotary, touching `_square_kernel, _norm_scale_kernel, vision_rms_norm`; `tests/models/test_deepseek_v4_vl.py` modified +77/-0 (77 lines); hunks: -10,6 +10,16; -68,3 +78,70 @@ def interleaved_weights():; symbols: _FakeLanguageModel, interleaved_weights, test_vision_rms_norm_preserves_reference_rounding, test_vision_qk_rotary_preserves_packed_positions, touching `_FakeLanguageModel, interleaved_weights, test_vision_rms_norm_preserves_reference_rounding`; `vllm/models/deepseek_v4/common/vision.py` modified +14/-18 (32 lines); hunks: -42,6 +42,11; -64,23 +69,14 @@ def get_vision_cos_sin(; symbols: get_vision_cos_sin, apply_rotary, DeepseekV4RMSNorm, __init__, touching `get_vision_cos_sin, apply_rotary, DeepseekV4RMSNorm`.
- Code diff details:
  - `vllm/models/deepseek_v4/common/ops/vision.py` added +184/-0 (184 lines); hunks: -0,0 +1,184; symbols: _square_kernel, _norm_scale_kernel, vision_rms_norm, apply_rotary
  - `tests/models/test_deepseek_v4_vl.py` modified +77/-0 (77 lines); hunks: -10,6 +10,16; -68,3 +78,70 @@ def interleaved_weights():; symbols: _FakeLanguageModel, interleaved_weights, test_vision_rms_norm_preserves_reference_rounding, test_vision_qk_rotary_preserves_packed_positions
  - `vllm/models/deepseek_v4/common/vision.py` modified +14/-18 (32 lines); hunks: -42,6 +42,11; -64,23 +69,14 @@ def get_vision_cos_sin(; symbols: get_vision_cos_sin, apply_rotary, DeepseekV4RMSNorm, __init__
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v4/common/ops/vision.py
@@ -0,0 +1,184 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import torch
+from vllm.platforms import current_platform
+from vllm.triton_utils import tl, triton
+@triton.jit
diff -- tests/models/test_deepseek_v4_vl.py
@@ -10,6 +10,16 @@
+from vllm.models.deepseek_v4.common.ops.vision import (
+    apply_rotary,
+    vision_qk_rotary,
+    vision_spatial_merge,
+)
+from vllm.models.deepseek_v4.common.vision import (
diff -- vllm/models/deepseek_v4/common/vision.py
@@ -42,6 +42,11 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v4/common/ops/vision.py` added +184/-0; `vllm/models/deepseek_v4/common/vision.py` modified +14/-18
  - tests: `tests/models/test_deepseek_v4_vl.py` modified +77/-0
- Risk and verification: The selected diff files include tests in `tests/models/test_deepseek_v4_vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #68391 - [ROCm][CI][Test] Spawn the workers in the DSv4.1 mono merge AB test

- Link: https://github.com/vllm-project/vllm/pull/68391
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_dsv41_mono_layers.py`; associated commits `abfa95d34fe8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +3/-0, 10 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_dsv41_mono_layers.py` modified +3/-0 (3 lines); hunks: -469,6 +469,9 @@ def _merged_matches_two_launches(vllm_runner, monkeypatch) -...; symbols: _merged_matches_two_launches, touching `_merged_matches_two_launches`.
- Code diff details:
  - `tests/models/test_dsv41_mono_layers.py` modified +3/-0 (3 lines); hunks: -469,6 +469,9 @@ def _merged_matches_two_launches(vllm_runner, monkeypatch) -...; symbols: _merged_matches_two_launches
- Key code excerpts:

```diff
diff -- tests/models/test_dsv41_mono_layers.py
@@ -469,6 +469,9 @@ def _merged_matches_two_launches(vllm_runner, monkeypatch) -> None:
+    # The workers must import this module with MERGE_AB set: forked ones keep
+    # the pytest process's import, made without it, and skip the patches.
+    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_dsv41_mono_layers.py` modified +3/-0
- Risk and verification: The selected diff files include tests in `tests/models/test_dsv41_mono_layers.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #68211 - [Frontend][DeepSeek-V4.1] Render tool search like deepseek-recipe

- Link: https://github.com/vllm-project/vllm/pull/68211
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tokenizers_/fixtures/deepseek_v41/tool_search_references.txt`, `tests/tokenizers_/test_deepseek_v41.py`, `vllm/tokenizers/deepseek_v41.py`, `vllm/tokenizers/deepseek_v41_encoding.py`; associated commits `c0d8697c5b0a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +176/-7, 263 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/tokenizers/deepseek_v41.py` modified +63/-5 (68 lines); hunks: -31,6 +31,8 @@ def _normalize_messages(; -51,6 +53,7 @@ def _normalize_messages(; symbols: _normalize_messages, _is_deferred, _tool_schema, touching `_normalize_messages, _is_deferred, _tool_schema`; `tests/tokenizers_/test_deepseek_v41.py` modified +59/-0 (59 lines); hunks: -319,6 +319,65 @@ def test_tool_references_render_as_tool_names():; symbols: test_tool_references_render_as_tool_names, function_tool, tool_search_messages, test_tool_references_list_deferred_tools_like_deepseek_recipe, touching `test_tool_references_render_as_tool_names, function_tool, tool_search_messages`; `tests/tokenizers_/fixtures/deepseek_v41/tool_search_references.txt` added +43/-0 (43 lines); hunks: -0,0 +1,43; `vllm/tokenizers/deepseek_v41_encoding.py` modified +7/-0 (7 lines); hunks: -8,6 +8,8; -389,6 +391,11 @@ def render_message(; symbols: render_message, touching `render_message`.
- Code diff details:
  - `vllm/tokenizers/deepseek_v41.py` modified +63/-5 (68 lines); hunks: -31,6 +31,8 @@ def _normalize_messages(; -51,6 +53,7 @@ def _normalize_messages(; symbols: _normalize_messages, _is_deferred, _tool_schema
  - `tests/tokenizers_/test_deepseek_v41.py` modified +59/-0 (59 lines); hunks: -319,6 +319,65 @@ def test_tool_references_render_as_tool_names():; symbols: test_tool_references_render_as_tool_names, function_tool, tool_search_messages, test_tool_references_list_deferred_tools_like_deepseek_recipe
  - `tests/tokenizers_/fixtures/deepseek_v41/tool_search_references.txt` added +43/-0 (43 lines); hunks: -0,0 +1,43
  - `vllm/tokenizers/deepseek_v41_encoding.py` modified +7/-0 (7 lines); hunks: -8,6 +8,8; -389,6 +391,11 @@ def render_message(; symbols: render_message
- Key code excerpts:

```diff
diff -- vllm/tokenizers/deepseek_v41.py
@@ -31,6 +31,8 @@ def _normalize_messages(
+    # A tool_reference renders as the tool name; `_add_updated_tool_schemas`
+    # lists the referenced tools after the user turn.
@@ -51,6 +53,7 @@ def _normalize_messages(
+            tool_references = []
@@ -66,20 +69,60 @@ def _normalize_messages(
-                    # The system prompt already lists every tool, deferred
diff -- tests/tokenizers_/test_deepseek_v41.py
@@ -319,6 +319,65 @@ def test_tool_references_render_as_tool_names():
+def function_tool(name, description, parameters, deferred):
+    function = {"name": name, "description": description, "parameters": parameters}
+    return {"type": "function", "function": function, "defer_loading": deferred}
+TOOL_SEARCH_TOOLS = [
+    function_tool(
+        "tool_search",
diff -- tests/tokenizers_/fixtures/deepseek_v41/tool_search_references.txt
@@ -0,0 +1,43 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/tokenizers/deepseek_v41.py` modified +63/-5; `vllm/tokenizers/deepseek_v41_encoding.py` modified +7/-0
  - tests: `tests/tokenizers_/test_deepseek_v41.py` modified +59/-0; `tests/tokenizers_/fixtures/deepseek_v41/tool_search_references.txt` added +43/-0
- Risk and verification: The selected diff files include tests in `tests/tokenizers_/test_deepseek_v41.py`, `tests/tokenizers_/fixtures/deepseek_v41/tool_search_references.txt`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #68556 - [Recipe] DeepSeek-V4.1-Flash: GB300 Dynamo AgentX presets from InferenceX #5015

- Link: https://github.com/vllm-project/vllm/pull/68556
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; associated commits `545ef0818956`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +269/-61, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +269/-61 (330 lines).
- Code diff details:
  - `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +269/-61 (330 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +269/-61
- Risk and verification: The matched documentation or recipe is in `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #67364 - [ROCm][Perf][DSv4.1] Insert the compressed KV cache inside the compression launch

- Link: https://github.com/vllm-project/vllm/pull/67364
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_dsv41_mono_decode.py`, `vllm/models/deepseek_v41/amd/mono_decode.py`, `vllm/models/deepseek_v41/amd/rocm.py`, `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py`, `vllm/models/deepseek_v41/compressor.py`; associated commits `5e2b45e993cc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +356/-19, 550 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py` modified +131/-4 (135 lines); hunks: -32,6 +32,9 @@ def fused_save_compress_norm(; -65,6 +68,10 @@ def fused_save_compress_norm(; symbols: fused_save_compress_norm, touching `fused_save_compress_norm`; `tests/models/test_dsv41_mono_decode.py` modified +44/-0 (44 lines); hunks: -17,6 +17,7; -204,6 +205,49 @@ def test_index_source_selects_between_the_kernels(run):; symbols: test_index_source_selects_between_the_kernels, test_index_source_compressor_writes_its_main_cache_rows, Compressor, __call__, touching `test_index_source_selects_between_the_kernels, test_index_source_compressor_writes_its_main_cache_rows, Compressor`; `vllm/models/deepseek_v41/compressor.py` modified +15/-0 (15 lines); hunks: -12,6 +12,7; -357,6 +358,7 @@ def forward(; symbols: forward, insert_cache, touching `forward, insert_cache`; `vllm/models/deepseek_v41/amd/rocm.py` modified +1/-3 (4 lines); hunks: -807,9 +807,7 @@ def compressor_chain():; symbols: compressor_chain, indexer_weights_chain, touching `compressor_chain, indexer_weights_chain`.
- Code diff details:
  - `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py` modified +131/-4 (135 lines); hunks: -32,6 +32,9 @@ def fused_save_compress_norm(; -65,6 +68,10 @@ def fused_save_compress_norm(; symbols: fused_save_compress_norm
  - `tests/models/test_dsv41_mono_decode.py` modified +44/-0 (44 lines); hunks: -17,6 +17,7; -204,6 +205,49 @@ def test_index_source_selects_between_the_kernels(run):; symbols: test_index_source_selects_between_the_kernels, test_index_source_compressor_writes_its_main_cache_rows, Compressor, __call__
  - `vllm/models/deepseek_v41/compressor.py` modified +15/-0 (15 lines); hunks: -12,6 +12,7; -357,6 +358,7 @@ def forward(; symbols: forward, insert_cache
  - `vllm/models/deepseek_v41/amd/rocm.py` modified +1/-3 (4 lines); hunks: -807,9 +807,7 @@ def compressor_chain():; symbols: compressor_chain, indexer_weights_chain
  - `vllm/models/deepseek_v41/amd/mono_decode.py` modified +1/-2 (3 lines); hunks: -348,8 +348,7 @@ def _select(; symbols: _select
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py
@@ -32,6 +32,9 @@ def fused_save_compress_norm(
+    kv_cache: torch.Tensor | None = None,
+    kv_slot_mapping: torch.Tensor | None = None,
+    cos_sin_cache: torch.Tensor | None = None,
@@ -65,6 +68,10 @@ def fused_save_compress_norm(
+        kv_cache: Paged fp8_ds_mla main cache (uint8 584 B records) to insert
+            the latent into, as `rope_quant_insert` does.
diff -- tests/models/test_dsv41_mono_decode.py
@@ -17,6 +17,7 @@
+from vllm.platforms import current_platform
@@ -204,6 +205,49 @@ def test_index_source_selects_between_the_kernels(run):
+@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="needs a GPU")
+def test_index_source_compressor_writes_its_main_cache_rows():
+    calls = []
+    rotary, indexer_rotary = object(), object()
diff -- vllm/models/deepseek_v41/compressor.py
@@ -12,6 +12,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py` modified +131/-4; `vllm/models/deepseek_v41/compressor.py` modified +15/-0; `vllm/models/deepseek_v41/amd/rocm.py` modified +1/-3; `vllm/models/deepseek_v41/amd/mono_decode.py` modified +1/-2
  - tests: `tests/models/test_dsv41_mono_decode.py` modified +44/-0
- Risk and verification: The selected diff files include tests in `tests/models/test_dsv41_mono_decode.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #67365 - [ROCm][Perf][DSv4.1] Pack the decode sparse-MLA ragged top-k in one launch from the MXFP4 indexer's row bounds

- Link: https://github.com/vllm-project/vllm/pull/67365
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `tests/kernels/models/amd/test_dsv41_gfx942_decode_meta.py`, `vllm/models/deepseek_v41/amd/rocm.py`; associated commits `370a3a7adcd2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +220/-2, 343 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/rocm.py` modified +140/-0 (140 lines); hunks: -55,6 +55,9; -215,13 +218,130 @@ def _pack_global_topk_ragged_kernel(; symbols: _pack_global_topk_ragged_kernel, _pack_topk_ragged_from_lens_kernel, _pack_topk_ragged_from_lens, _mxfp4_decode_row_lens, touching `_pack_global_topk_ragged_kernel, _pack_topk_ragged_from_lens_kernel, _pack_topk_ragged_from_lens`; `tests/kernels/models/amd/test_dsv41_gfx942_decode_meta.py` modified +29/-0 (29 lines); hunks: -256,3 +256,32 @@ def test_topk_pack_matches_vllm():; symbols: test_topk_pack_matches_vllm, test_topk_pack_from_row_lens_matches_vllm, touching `test_topk_pack_matches_vllm, test_topk_pack_from_row_lens_matches_vllm`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/rocm.py` modified +140/-0 (140 lines); hunks: -55,6 +55,9; -215,13 +218,130 @@ def _pack_global_topk_ragged_kernel(; symbols: _pack_global_topk_ragged_kernel, _pack_topk_ragged_from_lens_kernel, _pack_topk_ragged_from_lens, _mxfp4_decode_row_lens
  - `tests/kernels/models/amd/test_dsv41_gfx942_decode_meta.py` modified +29/-0 (29 lines); hunks: -256,3 +256,32 @@ def test_topk_pack_matches_vllm():; symbols: test_topk_pack_matches_vllm, test_topk_pack_from_row_lens_matches_vllm
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/rocm.py
@@ -55,6 +55,9 @@
+from vllm.v1.attention.backends.mla.rocm_paged_mxfp4_indexer import (
+    RocmMxfp4IndexerMetadata,
+)
@@ -215,13 +218,130 @@ def _pack_global_topk_ragged_kernel(
+_RAGGED_FROM_LENS_MAX_ROWS = 1024
+@triton.jit
diff -- tests/kernels/models/amd/test_dsv41_gfx942_decode_meta.py
@@ -256,3 +256,32 @@ def test_topk_pack_matches_vllm():
+@pytest.mark.parametrize("rows", [1024, 2048])
+def test_topk_pack_from_row_lens_matches_vllm(rows):
+    from vllm.models.deepseek_v41.amd import rocm
+    g = torch.Generator().manual_seed(rows)
+    block_size = 64
+    row_lens = torch.randint(0, 2 * TOPK, (rows,), generator=g, dtype=torch.int32)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/rocm.py` modified +140/-0
  - tests: `tests/kernels/models/amd/test_dsv41_gfx942_decode_meta.py` modified +29/-0
- Risk and verification: The selected diff files include tests in `tests/kernels/models/amd/test_dsv41_gfx942_decode_meta.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #60153 - [ROCm][DSv4.1][Perf] Fuse the gfx942 mHC seam in the V4.1 AMD model

- Link: https://github.com/vllm-project/vllm/pull/60153
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/amd/mhc.py`, `vllm/models/deepseek_v41/amd/model.py`; associated commits `deac6e19d4cd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +347/-3, 444 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/mhc.py` modified +101/-1 (102 lines); hunks: -1,6 +1,16; -9,6 +19,7; symbols: mhc_pre_delayed_mxfp8, supports_mhc_seam, mhc_pre_delayed_seam, touching `mhc_pre_delayed_mxfp8, supports_mhc_seam, mhc_pre_delayed_seam`; `vllm/models/deepseek_v41/amd/model.py` modified +18/-2 (20 lines); hunks: -73,10 +73,13; -343,6 +346,19 @@ def __init__(; symbols: __init__, forward, write_kv, touching `__init__, forward, write_kv`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/mhc.py` modified +101/-1 (102 lines); hunks: -1,6 +1,16; -9,6 +19,7; symbols: mhc_pre_delayed_mxfp8, supports_mhc_seam, mhc_pre_delayed_seam
  - `vllm/models/deepseek_v41/amd/model.py` modified +18/-2 (20 lines); hunks: -73,10 +73,13; -343,6 +346,19 @@ def __init__(; symbols: __init__, forward, write_kv
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/mhc.py
@@ -1,6 +1,16 @@
-"""Overlap the DSV4.1 mHC gate projection with the next sublayer on ROCm."""
+"""The DSV4.1 delayed mHC seams on ROCm.
+On gfx950, `mhc_pre_delayed_overlap` moves the gate projection onto a side
+stream, overlapped with the next sublayer. On gfx942, `mhc_pre_delayed_seam`
+runs AITER's `mhc_fused_post_pre_delayed`, which applies the previous
+sublayer's post, collapses the residual with the carried pre-mix and computes
diff -- vllm/models/deepseek_v41/amd/model.py
@@ -73,10 +73,13 @@
+    MHC_SEAM_MIN_TOKENS,
+    mhc_pre_delayed_seam,
+    supports_mhc_seam,
@@ -343,6 +346,19 @@ def __init__(
+        # On gfx942, seams with a post block run as one AITER call
+        # from MHC_SEAM_MIN_TOKENS tokens.
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/mhc.py` modified +101/-1; `vllm/models/deepseek_v41/amd/model.py` modified +18/-2
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/amd/mhc.py`, `vllm/models/deepseek_v41/amd/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #67539 - [Feature][DSv4.1] Engram pool: split Engram tables across engines over NVLink or RDMA

- Link: https://github.com/vllm-project/vllm/pull/67539
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/common/engram.py`, `vllm/models/deepseek_v41/nvidia/model.py`, `vllm/models/deepseek_v41/nvidia/ops/engram_fabric_table.py`, `vllm/models/deepseek_v41/nvidia/ops/engram_pool.py`; associated commits `e2881cef2e03`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +3213/-215, 3713 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/ops/engram_pool.py` added +288/-0 (288 lines); hunks: -0,0 +1,288; symbols: _dequant_rows_kernel, _unpack_fp8_kernel, PoolEngramEmbedding, __init__, touching `_dequant_rows_kernel, _unpack_fp8_kernel, PoolEngramEmbedding`; `vllm/models/deepseek_v41/common/engram.py` modified +10/-98 (108 lines); hunks: -26,8 +26,6; -736,62 +734,6 @@ def gather_errors(group: GroupCoordinator, error: str | Non...; symbols: gather_errors, EngramPeerGroup, __init__, all_gather, touching `gather_errors, EngramPeerGroup, __init__`; `vllm/models/deepseek_v41/nvidia/ops/engram_fabric_table.py` modified +0/-55 (55 lines); hunks: -4,7 +4,6; -19,7 +18,6; symbols: _gpu_view, _unmap_slices, PeerTableMappings, __init__, touching `_gpu_view, _unmap_slices, PeerTableMappings`; `vllm/models/deepseek_v41/nvidia/model.py` modified +9/-2 (11 lines); hunks: -400,7 +400,11 @@ def __init__(; -1034,7 +1038,10 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: st...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/ops/engram_pool.py` added +288/-0 (288 lines); hunks: -0,0 +1,288; symbols: _dequant_rows_kernel, _unpack_fp8_kernel, PoolEngramEmbedding, __init__
  - `vllm/models/deepseek_v41/common/engram.py` modified +10/-98 (108 lines); hunks: -26,8 +26,6; -736,62 +734,6 @@ def gather_errors(group: GroupCoordinator, error: str | Non...; symbols: gather_errors, EngramPeerGroup, __init__, all_gather
  - `vllm/models/deepseek_v41/nvidia/ops/engram_fabric_table.py` modified +0/-55 (55 lines); hunks: -4,7 +4,6; -19,7 +18,6; symbols: _gpu_view, _unmap_slices, PeerTableMappings, __init__
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +9/-2 (11 lines); hunks: -400,7 +400,11 @@ def __init__(; -1034,7 +1038,10 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: st...; symbols: __init__
  - `vllm/config/engram.py` modified +66/-14 (80 lines); hunks: -1,9 +1,9; -25,6 +25,8; symbols: model_has_engram_layers, EngramConfig, _validate_shared_memory, verify_model_config
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/ops/engram_pool.py
@@ -0,0 +1,288 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""DSv4.1 Engram tables in an Engram pool (`vllm.distributed.engram_pool`): pool
+rows hold values then E8M0 scales; layers unpack MXFP8 WKV input as rows land."""
+import torch
+from torch import nn
diff -- vllm/models/deepseek_v41/common/engram.py
@@ -26,8 +26,6 @@
-from datetime import timedelta
-from functools import cache
@@ -736,62 +734,6 @@ def gather_errors(group: GroupCoordinator, error: str | None) -> str:
-class EngramPeerGroup:
-    """GPUs of several engines that split each Engram table over their HBM.
-    They meet only at startup, through a file store; lookups then read peers'
diff -- vllm/models/deepseek_v41/nvidia/ops/engram_fabric_table.py
@@ -4,7 +4,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/ops/engram_pool.py` added +288/-0; `vllm/models/deepseek_v41/common/engram.py` modified +10/-98; `vllm/models/deepseek_v41/nvidia/ops/engram_fabric_table.py` modified +0/-55; `vllm/models/deepseek_v41/nvidia/model.py` modified +9/-2; `vllm/config/engram.py` modified +66/-14
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/nvidia/ops/engram_pool.py`, `vllm/models/deepseek_v41/common/engram.py`, `vllm/models/deepseek_v41/nvidia/ops/engram_fabric_table.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #69023 - [Bugfix][DSv4.1] Read the DSpark draft's native mega MoE flag from its layers

- Link: https://github.com/vllm-project/vllm/pull/69023
- Status/date: merged / 2026-11-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/nvidia/specialized_decode/runtime/draft.py`; associated commits `2f170a0fed20`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-1, 9 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/specialized_decode/runtime/draft.py` modified +1/-1 (2 lines); hunks: -108,7 +108,7 @@ class DraftDecode:; symbols: DraftDecode, __init__, touching `DraftDecode, __init__`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/specialized_decode/runtime/draft.py` modified +1/-1 (2 lines); hunks: -108,7 +108,7 @@ class DraftDecode:; symbols: DraftDecode, __init__
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/specialized_decode/runtime/draft.py
@@ -108,7 +108,7 @@ class DraftDecode:
-        if backbone.use_sequence_parallel or backbone.use_native_mega_moe:
+        if backbone.use_sequence_parallel or backbone.layers[0].ffn.use_native_mega_moe:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/specialized_decode/runtime/draft.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/nvidia/specialized_decode/runtime/draft.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #69446 - [Bugfix][DSv4.1] Keep MXFP8 linear weights in FP8 on SM90 at TP1

- Link: https://github.com/vllm-project/vllm/pull/69446
- Status/date: merged / 2026-11-23
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/deepseek_v41/nvidia/test_quantization.py`, `vllm/models/deepseek_v41/nvidia/quantization.py`; associated commits `822bbd577ba3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +47/-14, 106 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/deepseek_v41/nvidia/test_quantization.py` modified +38/-10 (48 lines); hunks: -24,22 +24,34 @@ def _platform(capability):; -51,6 +63,22 @@ def test_mxfp8_linear_as_bf16(monkeypatch, capability, backen...; symbols: _platform, test_mxfp8_linear_as_bf16, test_mxfp8_linear_method_is_stock_at_sm90_tp1, touching `_platform, test_mxfp8_linear_as_bf16, test_mxfp8_linear_method_is_stock_at_sm90_tp1`; `vllm/models/deepseek_v41/nvidia/quantization.py` modified +9/-4 (13 lines); hunks: -5,9 +5,9; -24,6 +24,7; symbols: mxfp8_linear_as_bf16, touching `mxfp8_linear_as_bf16`.
- Code diff details:
  - `tests/models/deepseek_v41/nvidia/test_quantization.py` modified +38/-10 (48 lines); hunks: -24,22 +24,34 @@ def _platform(capability):; -51,6 +63,22 @@ def test_mxfp8_linear_as_bf16(monkeypatch, capability, backen...; symbols: _platform, test_mxfp8_linear_as_bf16, test_mxfp8_linear_method_is_stock_at_sm90_tp1
  - `vllm/models/deepseek_v41/nvidia/quantization.py` modified +9/-4 (13 lines); hunks: -5,9 +5,9; -24,6 +24,7; symbols: mxfp8_linear_as_bf16
- Key code excerpts:

```diff
diff -- tests/models/deepseek_v41/nvidia/test_quantization.py
@@ -24,22 +24,34 @@ def _platform(capability):
-    ("capability", "backend", "per_quant", "expected"),
+    ("capability", "backend", "per_quant", "expected", "tp_size"),
-        (80, "auto", None, True),
-        (90, "auto", None, True),
-        (89, "auto", None, False),
-        (100, "auto", None, False),
diff -- vllm/models/deepseek_v41/nvidia/quantization.py
@@ -5,9 +5,9 @@
-- On A100 (SM80) and H100 (SM90) the MXFP8 linear layers run as BF16 GEMMs on
-  weights dequantized once at load, and decode steps of a few rows on an FP8
-  GEMV kernel that reads a packed copy of the FP8 weights.
+- On A100 (SM80) and H100 (SM90, except at TP1) the MXFP8 linear layers run
+  as BF16 GEMMs on weights dequantized once at load, and decode steps of a few
+  rows on an FP8 GEMV kernel that reads a packed copy of the FP8 weights.
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/deepseek_v41/nvidia/test_quantization.py` modified +38/-10
  - runtime: `vllm/models/deepseek_v41/nvidia/quantization.py` modified +9/-4
- Risk and verification: The selected diff files include tests in `tests/models/deepseek_v41/nvidia/test_quantization.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #69752 - [ROCm][Docs] DeepSeek-V4.1-Flash: MI355X AgentX TP and DP presets from InferenceX #5195

- Link: https://github.com/vllm-project/vllm/pull/69752
- Status/date: merged / 2026-11-24
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; associated commits `97245ef4e576`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +227/-227, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +227/-227 (454 lines).
- Code diff details:
  - `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +227/-227 (454 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +227/-227
- Risk and verification: The matched documentation or recipe is in `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #69707 - [CI][ROCm][DSv4.1] Pool 16 decode pairs at TP8 in the mono layers test

- Link: https://github.com/vllm-project/vllm/pull/69707
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_dsv41_mono_layers.py`; associated commits `2e53ef6cfd97`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +79/-38, 170 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_dsv41_mono_layers.py` modified +79/-38 (117 lines); hunks: -59,6 +59,15; -237,6 +246,12 @@ def pos_hook(module, args, kwargs):; symbols: _decodes, _arch, pos_hook, reset_capture, touching `_decodes, _arch, pos_hook`.
- Code diff details:
  - `tests/models/test_dsv41_mono_layers.py` modified +79/-38 (117 lines); hunks: -59,6 +59,15; -237,6 +246,12 @@ def pos_hook(module, args, kwargs):; symbols: _decodes, _arch, pos_hook, reset_capture
- Key code excerpts:

```diff
diff -- tests/models/test_dsv41_mono_layers.py
@@ -59,6 +59,15 @@
+def _decodes(tp: int, arch: str) -> int:
+    """Decodes an engine runs, so that `_decodes(tp, arch) ** 2` pairs are pooled.
+    vLLM's path is not deterministic at TP8 on cdna4, so one decode's flipped
+    share is a draw rather than a rate.
+    """
+    return 4 if (tp, arch) == (8, "cdna4") else 1
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_dsv41_mono_layers.py` modified +79/-38
- Risk and verification: The selected diff files include tests in `tests/models/test_dsv41_mono_layers.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65555 - [ROCm][DSv4.1] Score the sparse-indexer prefill on ShardQ token slices

- Link: https://github.com/vllm-project/vllm/pull/65555
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `tests/kernels/attention/test_rocm_dsv41_indexer_shardq.py`, `vllm/models/deepseek_v41/amd/rocm.py`; associated commits `e83c9daa25a7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +490/-18, 771 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/rocm.py` modified +18/-1 (19 lines); hunks: -7,7 +7,7; -95,6 +95,18 @@ def _trust_dsv4_extra_cache_nan_free(; symbols: _trust_dsv4_extra_cache_nan_free, _indexer_shardq_enabled, _aiter_sparse_mla_enabled, __init__, touching `_trust_dsv4_extra_cache_nan_free, _indexer_shardq_enabled, _aiter_sparse_mla_enabled`; `tests/kernels/attention/test_rocm_dsv41_indexer_shardq.py` added +211/-0 (211 lines); hunks: -0,0 +1,211; symbols: _aiter, _cache, _chunks, _run, touching `_aiter, _cache, _chunks`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/rocm.py` modified +18/-1 (19 lines); hunks: -7,7 +7,7; -95,6 +95,18 @@ def _trust_dsv4_extra_cache_nan_free(; symbols: _trust_dsv4_extra_cache_nan_free, _indexer_shardq_enabled, _aiter_sparse_mla_enabled, __init__
  - `tests/kernels/attention/test_rocm_dsv41_indexer_shardq.py` added +211/-0 (211 lines); hunks: -0,0 +1,211; symbols: _aiter, _cache, _chunks, _run
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/rocm.py
@@ -7,7 +7,7 @@
-from vllm.config import VllmConfig, get_current_vllm_config
+from vllm.config import CUDAGraphMode, VllmConfig, get_current_vllm_config
@@ -95,6 +95,18 @@ def _trust_dsv4_extra_cache_nan_free(
+def _indexer_shardq_enabled(vllm_config: VllmConfig) -> bool:
+    parallel = vllm_config.parallel_config
+    cudagraph_mode = vllm_config.compilation_config.cudagraph_mode or CUDAGraphMode.NONE
diff -- tests/kernels/attention/test_rocm_dsv41_indexer_shardq.py
@@ -0,0 +1,211 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""ShardQ split of the ROCm FP8 sparse-indexer prefill (DeepSeek-V4.1).
+One GPU plays every TP rank: each rank scores its zigzag tokens, which must
+select what the replicated run selects for them, including a candidate
+consumer whose candidate rows of other ranks hold junk; the exchange then puts
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/rocm.py` modified +18/-1
  - tests: `tests/kernels/attention/test_rocm_dsv41_indexer_shardq.py` added +211/-0
- Risk and verification: The selected diff files include tests in `tests/kernels/attention/test_rocm_dsv41_indexer_shardq.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #70067 - [Bugfix][DSv4.1] Avoid GPU CPU sync in eager _build_image_span

- Link: https://github.com/vllm-project/vllm/pull/70067
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v4_vl.py`, `vllm/models/deepseek_v41/common/vl_cudagraph.py`; associated commits `47c0f890d608`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +163/-20, 227 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_deepseek_v4_vl.py` modified +145/-0 (145 lines); hunks: -3,11 +3,18; -20,6 +27,16; symbols: _FakeLanguageModel, test_vision_spatial_merge_preserves_channel_order_and_padding, _SpanHost, __init__, touching `_FakeLanguageModel, test_vision_spatial_merge_preserves_channel_order_and_padding, _SpanHost`; `vllm/models/deepseek_v41/common/vl_cudagraph.py` modified +18/-20 (38 lines); hunks: -30,7 +30,7; -65,14 +65,21 @@ def _build_image_span(; symbols: _build_image_span, _get_grid_list, postprocess_encoder_output, touching `_build_image_span, _get_grid_list, postprocess_encoder_output`.
- Code diff details:
  - `tests/models/test_deepseek_v4_vl.py` modified +145/-0 (145 lines); hunks: -3,11 +3,18; -20,6 +27,16; symbols: _FakeLanguageModel, test_vision_spatial_merge_preserves_channel_order_and_padding, _SpanHost, __init__
  - `vllm/models/deepseek_v41/common/vl_cudagraph.py` modified +18/-20 (38 lines); hunks: -30,7 +30,7; -65,14 +65,21 @@ def _build_image_span(; symbols: _build_image_span, _get_grid_list, postprocess_encoder_output
- Key code excerpts:

```diff
diff -- tests/models/test_deepseek_v4_vl.py
@@ -3,11 +3,18 @@
+from functools import partial
+from types import SimpleNamespace
+from PIL import Image
+import vllm.utils.gpu_sync_debug as gpu_sync_debug
+from tests.models.registry import HF_EXAMPLE_MODELS
+from tests.models.utils import dummy_hf_overrides
diff -- vllm/models/deepseek_v41/common/vl_cudagraph.py
@@ -30,7 +30,7 @@
-from .mm_preprocess import IMAGE, IMAGE_END, IMAGE_NEW_LINE, IMAGE_START
+from .mm_preprocess import IMAGE, IMAGE_END, IMAGE_NEW_LINE
@@ -65,14 +65,21 @@ def _build_image_span(
-        types = types.to(image_embeds.device)
-        span = image_embeds.new_empty(types.numel(), image_embeds.shape[-1])
-        dtype = image_embeds.dtype
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_deepseek_v4_vl.py` modified +145/-0
  - runtime: `vllm/models/deepseek_v41/common/vl_cudagraph.py` modified +18/-20
- Risk and verification: The selected diff files include tests in `tests/models/test_deepseek_v4_vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #64435 - [DSv4.1][PCP] Support image input

- Link: https://github.com/vllm-project/vllm/pull/64435
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `tests/distributed/test_deepseek_v41_multimodal_pcp.py`; associated commits `6311f4474f34`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +186/-5, 256 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/distributed/test_deepseek_v41_multimodal_pcp.py` added +93/-0 (93 lines); hunks: -0,0 +1,93; symbols: test_deepseek_v41_image_pcp, touching `test_deepseek_v41_image_pcp`; `vllm/v1/worker/gpu/model_states/default.py` modified +10/-2 (12 lines); hunks: -154,13 +154,21 @@ def prepare_inputs_embeds(; symbols: prepare_inputs_embeds, touching `prepare_inputs_embeds`; `vllm/v1/worker/gpu/pcp_manager.py` modified +8/-2 (10 lines); hunks: -10,6 +10,7; -170,8 +171,13 @@ def validate_config(; symbols: validate_config, touching `validate_config`; `vllm/v1/worker/gpu/mm/encoder_runner.py` modified +3/-0 (3 lines); hunks: -258,6 +258,9 @@ def gather_mm_embeddings(; symbols: gather_mm_embeddings, touching `gather_mm_embeddings`.
- Code diff details:
  - `tests/distributed/test_deepseek_v41_multimodal_pcp.py` added +93/-0 (93 lines); hunks: -0,0 +1,93; symbols: test_deepseek_v41_image_pcp
  - `vllm/v1/worker/gpu/model_states/default.py` modified +10/-2 (12 lines); hunks: -154,13 +154,21 @@ def prepare_inputs_embeds(; symbols: prepare_inputs_embeds
  - `vllm/v1/worker/gpu/pcp_manager.py` modified +8/-2 (10 lines); hunks: -10,6 +10,7; -170,8 +171,13 @@ def validate_config(; symbols: validate_config
  - `vllm/v1/worker/gpu/mm/encoder_runner.py` modified +3/-0 (3 lines); hunks: -258,6 +258,9 @@ def gather_mm_embeddings(; symbols: gather_mm_embeddings
- Key code excerpts:

```diff
diff -- tests/distributed/test_deepseek_v41_multimodal_pcp.py
@@ -0,0 +1,93 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Real-weight image PCP regression, selected by the four-GPU PCP nightly."""
+import pytest
+import regex as re
+from vllm import SamplingParams
diff -- vllm/v1/worker/gpu/model_states/default.py
@@ -154,13 +154,21 @@ def prepare_inputs_embeds(
+        if self.supports_mm_inputs:
+            self.execute_mm_encoder(scheduled_encoder_inputs)
+        if input_batch.num_tokens == 0:
+            # Idle PCP ranks still run the padded forward, but embedding an
+            # empty token batch can launch an invalid TP all-reduce kernel.
+            return self.dummy_inputs_embeds(
diff -- vllm/v1/worker/gpu/pcp_manager.py
@@ -10,6 +10,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/distributed/test_deepseek_v41_multimodal_pcp.py` added +93/-0
  - runtime: `vllm/v1/worker/gpu/model_states/default.py` modified +10/-2; `vllm/v1/worker/gpu/pcp_manager.py` modified +8/-2; `vllm/v1/worker/gpu/mm/encoder_runner.py` modified +3/-0
- Risk and verification: The selected diff files include tests in `tests/distributed/test_deepseek_v41_multimodal_pcp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #70271 - [Rust Frontend][DeepSeek V4.1] Encode special-token spellings in client text as plain text

- Link: https://github.com/vllm-project/vllm/pull/70271
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/chat/src/renderer/deepseek_v4/mod.rs`, `rust/src/chat/src/renderer/deepseek_v41/mod.rs`, `rust/src/chat/src/renderer/deepseek_v41/tests.rs`; associated commits `918f9c3e06e2`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 6 files, +421/-141, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/chat/src/renderer/deepseek_v41/tests.rs` modified +140/-16 (156 lines); `rust/src/chat/src/renderer/deepseek_v41/mod.rs` modified +19/-5 (24 lines); `rust/src/chat/src/renderer/deepseek_v4/mod.rs` modified +1/-6 (7 lines).
- Code diff details:
  - `rust/src/chat/src/renderer/deepseek_v41/tests.rs` modified +140/-16 (156 lines)
  - `rust/src/chat/src/renderer/deepseek_v41/mod.rs` modified +19/-5 (24 lines)
  - `rust/src/chat/src/renderer/deepseek_v4/mod.rs` modified +1/-6 (7 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - other: `rust/src/chat/src/renderer/deepseek_v41/tests.rs` modified +140/-16; `rust/src/chat/src/renderer/deepseek_v41/mod.rs` modified +19/-5; `rust/src/chat/src/renderer/deepseek_v4/mod.rs` modified +1/-6
- Risk and verification: No explicit test appears among the selected files; future edits should add or run model loading, short generation, and parser/multimodal regression checks.

### PR #68468 - [Bugfix][DeepSeek v4.1] Align with `deepseek-recipe`: treat special tokens as plain text when part of user message or content read

- Link: https://github.com/vllm-project/vllm/pull/68468
- Status/date: merged / 2026-11-28
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tokenizers_/test_deepseek_v41.py`, `vllm/renderers/deepseek_v4.py`, `vllm/tokenizers/deepseek_v41.py`, `vllm/tokenizers/deepseek_v41_encoding.py`; associated commits `6cddaa4dd48c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +546/-69, 814 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/tokenizers_/test_deepseek_v41.py` modified +307/-34 (341 lines); hunks: -4,19 +4,25; -29,11 +35,11 @@ def render(messages, **kwargs):; symbols: render, tool_call, test_drop_thinking_keeps_current_turn_across_tool_results, test_rejects_image_placeholder_in_text, touching `render, tool_call, test_drop_thinking_keeps_current_turn_across_tool_results`; `vllm/tokenizers/deepseek_v41.py` modified +185/-22 (207 lines); hunks: -2,9 +2,14; -13,21 +18,67; symbols: _reject_image_placeholder, _make_escape, escape, _escape_deep, touching `_reject_image_placeholder, _make_escape, escape`; `vllm/tokenizers/deepseek_v41_encoding.py` modified +24/-13 (37 lines); hunks: -268,6 +268,29 @@ def render_tools(tools: List[Dict[str, Union[str, Dict[str,...; -276,19 +299,7 @@ def encode_arguments_to_dsml(tool_call: Dict[str, Any]) ->...; symbols: render_tools, parse_tool_call_arguments, encode_arguments_to_dsml, touching `render_tools, parse_tool_call_arguments, encode_arguments_to_dsml`; `vllm/renderers/deepseek_v4.py` modified +3/-0 (3 lines); hunks: -119,5 +119,8 @@ class DeepseekV41Renderer(DeepseekV4Renderer):; symbols: DeepseekV41Renderer, _apply_chat_template, touching `DeepseekV41Renderer, _apply_chat_template`.
- Code diff details:
  - `tests/tokenizers_/test_deepseek_v41.py` modified +307/-34 (341 lines); hunks: -4,19 +4,25; -29,11 +35,11 @@ def render(messages, **kwargs):; symbols: render, tool_call, test_drop_thinking_keeps_current_turn_across_tool_results, test_rejects_image_placeholder_in_text
  - `vllm/tokenizers/deepseek_v41.py` modified +185/-22 (207 lines); hunks: -2,9 +2,14; -13,21 +18,67; symbols: _reject_image_placeholder, _make_escape, escape, _escape_deep
  - `vllm/tokenizers/deepseek_v41_encoding.py` modified +24/-13 (37 lines); hunks: -268,6 +268,29 @@ def render_tools(tools: List[Dict[str, Union[str, Dict[str,...; -276,19 +299,7 @@ def encode_arguments_to_dsml(tool_call: Dict[str, Any]) ->...; symbols: render_tools, parse_tool_call_arguments, encode_arguments_to_dsml
  - `vllm/renderers/deepseek_v4.py` modified +3/-0 (3 lines); hunks: -119,5 +119,8 @@ class DeepseekV41Renderer(DeepseekV4Renderer):; symbols: DeepseekV41Renderer, _apply_chat_template
- Key code excerpts:

```diff
diff -- tests/tokenizers_/test_deepseek_v41.py
@@ -4,19 +4,25 @@
+import string
-from typing import cast
+from typing import Any, cast
+from tokenizers import AddedToken, Tokenizer, models
+from transformers import TokenizersBackend
-from vllm.tokenizers.deepseek_v41 import get_deepseek_v41_tokenizer
diff -- vllm/tokenizers/deepseek_v41.py
@@ -2,9 +2,14 @@
-from collections.abc import Iterator
+import functools
+import json
+import uuid
+from collections.abc import Callable, Iterator
+import regex as re
diff -- vllm/tokenizers/deepseek_v41_encoding.py
@@ -268,6 +268,29 @@ def render_tools(tools: List[Dict[str, Union[str, Dict[str, Any]]]]) -> str:
```

- Extracted files (not manually reviewed):
  - tests: `tests/tokenizers_/test_deepseek_v41.py` modified +307/-34
  - runtime: `vllm/tokenizers/deepseek_v41.py` modified +185/-22; `vllm/tokenizers/deepseek_v41_encoding.py` modified +24/-13; `vllm/renderers/deepseek_v4.py` modified +3/-0
- Risk and verification: The selected diff files include tests in `tests/tokenizers_/test_deepseek_v41.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #70258 - [ROCm][Perf][DSv4.1] Support dynamic EPLB with AITER MegaMoE

- Link: https://github.com/vllm-project/vllm/pull/70258
- Status/date: merged / 2026-11-29
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v4_aiter_mega_moe.py`, `vllm/models/deepseek_v4/amd/mega_moe.py`, `vllm/models/deepseek_v4/amd/model.py`, `vllm/models/deepseek_v41/amd/model.py`; associated commits `728ed0bb3b4b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +349/-19, 517 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v4/amd/mega_moe.py` modified +183/-9 (192 lines); hunks: -10,17 +10,21; -55,6 +59,65 @@ def _append_shared_expert_kernel(; symbols: _append_shared_expert_kernel, _eplb_place_experts_kernel, DeepseekV4AiterMegaMoEExperts, __init__, touching `_append_shared_expert_kernel, _eplb_place_experts_kernel, DeepseekV4AiterMegaMoEExperts`; `tests/models/test_deepseek_v4_aiter_mega_moe.py` modified +119/-0 (119 lines); hunks: -37,6 +37,7 @@ def _make_experts(; -56,6 +57,7 @@ def _make_experts(; symbols: _make_experts, test_experts_load_into_local_slots, test_eplb_redundant_slots_load_their_logical_expert, test_eplb_expert_weights_are_routed_expert_views, touching `_make_experts, test_experts_load_into_local_slots, test_eplb_redundant_slots_load_their_logical_expert`; `vllm/models/deepseek_v4/amd/model.py` modified +34/-4 (38 lines); hunks: -15,6 +15,7; -609,7 +610,9 @@ def forward_modular(; symbols: forward_modular, _validate_aiter_mega_moe_config, DeepseekV4MoE, touching `forward_modular, _validate_aiter_mega_moe_config, DeepseekV4MoE`; `vllm/models/deepseek_v41/amd/model.py` modified +13/-6 (19 lines); hunks: -114,6 +114,7 @@ class DeepseekV4MoE(DeepseekV4MoEBase):; -168,12 +169,18 @@ def __init__(; symbols: DeepseekV4MoE, __init__, _select_dsv4_attn_cls, touching `DeepseekV4MoE, __init__, _select_dsv4_attn_cls`.
- Code diff details:
  - `vllm/models/deepseek_v4/amd/mega_moe.py` modified +183/-9 (192 lines); hunks: -10,17 +10,21; -55,6 +59,65 @@ def _append_shared_expert_kernel(; symbols: _append_shared_expert_kernel, _eplb_place_experts_kernel, DeepseekV4AiterMegaMoEExperts, __init__
  - `tests/models/test_deepseek_v4_aiter_mega_moe.py` modified +119/-0 (119 lines); hunks: -37,6 +37,7 @@ def _make_experts(; -56,6 +57,7 @@ def _make_experts(; symbols: _make_experts, test_experts_load_into_local_slots, test_eplb_redundant_slots_load_their_logical_expert, test_eplb_expert_weights_are_routed_expert_views
  - `vllm/models/deepseek_v4/amd/model.py` modified +34/-4 (38 lines); hunks: -15,6 +15,7; -609,7 +610,9 @@ def forward_modular(; symbols: forward_modular, _validate_aiter_mega_moe_config, DeepseekV4MoE
  - `vllm/models/deepseek_v41/amd/model.py` modified +13/-6 (19 lines); hunks: -114,6 +114,7 @@ class DeepseekV4MoE(DeepseekV4MoEBase):; -168,12 +169,18 @@ def __init__(; symbols: DeepseekV4MoE, __init__, _select_dsv4_attn_cls
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v4/amd/mega_moe.py
@@ -10,17 +10,21 @@
+from vllm.distributed.eplb.eplb_state import EplbLayerState
+from vllm.model_executor.layers.fused_moe.eplb_triton import eplb_map_and_record
+from vllm.model_executor.models.utils import extract_layer_index
+from vllm.v1.worker.ubatching import dbo_current_ubatch_id
@@ -55,6 +59,65 @@ def _append_shared_expert_kernel(
+@triton.jit
diff -- tests/models/test_deepseek_v4_aiter_mega_moe.py
@@ -37,6 +37,7 @@ def _make_experts(
+    num_logical_experts=None,
@@ -56,6 +57,7 @@ def _make_experts(
+        num_logical_experts=num_logical_experts,
@@ -117,6 +119,54 @@ def test_experts_load_into_local_slots(monkeypatch):
+@pytest.mark.cpu_test
+def test_eplb_redundant_slots_load_their_logical_expert(monkeypatch):
diff -- vllm/models/deepseek_v4/amd/model.py
@@ -15,6 +15,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v4/amd/mega_moe.py` modified +183/-9; `vllm/models/deepseek_v4/amd/model.py` modified +34/-4; `vllm/models/deepseek_v41/amd/model.py` modified +13/-6
  - tests: `tests/models/test_deepseek_v4_aiter_mega_moe.py` modified +119/-0
- Risk and verification: The selected diff files include tests in `tests/models/test_deepseek_v4_aiter_mega_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #70867 - [Bugfix][DeepSeek-V4.1] Use Rubin's K=64 block-scaled MMA in specialized-decode routed-expert GEMMs

- Link: https://github.com/vllm-project/vllm/pull/70867
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_gemm_cute.py`; associated commits `c63ee4376ab5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +68/-22, 154 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_gemm_cute.py` modified +68/-22 (90 lines); hunks: -55,7 +55,12; -67,20 +72,22; symbols: tile_scale_bytes, _rubin_target, RoutedExpertGemm, _setup_attributes, touching `tile_scale_bytes, _rubin_target, RoutedExpertGemm`.
- Code diff details:
  - `vllm/models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_gemm_cute.py` modified +68/-22 (90 lines); hunks: -55,7 +55,12; -67,20 +72,22; symbols: tile_scale_bytes, _rubin_target, RoutedExpertGemm, _setup_attributes
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_gemm_cute.py
@@ -55,7 +55,12 @@
-  TRT-LLM-gen `t128x8` tactics, so every output is bitwise theirs;
+  TRT-LLM-gen `t128x8` tactics, so every output is bitwise theirs. Their
+  instruction is that of the tactics on the device: `m128x8x32` on
+  Blackwell (sm100f), the K = 64 `kind::mxf8f6f4` MMA on Rubin (sm107a,
+  `m128x8x64`), whose 64-term products round differently from two K = 32 ones
+  and which reads E2M1 A packed from shared memory (Blackwell's reads it
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_gemm_cute.py` modified +68/-22
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_gemm_cute.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #67930 - [Doc][ROCm] DeepSeek-V4.1-Flash: enable adaptive DSpark verification on MI300X, MI325X, MI350X and MI355X

- Link: https://github.com/vllm-project/vllm/pull/67930
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; associated commits `49f060998ac9`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +31/-23, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +31/-23 (54 lines).
- Code diff details:
  - `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +31/-23 (54 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +31/-23
- Risk and verification: The matched documentation or recipe is in `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #68033 - [ROCm][DSv4.1] gfx942 large-step MoE for decode steps above the mono limit

- Link: https://github.com/vllm-project/vllm/pull/68033
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `tests/kernels/models/amd/dsv41_largestep_reference.py`, `tests/kernels/models/amd/test_dsv41_largestep_moe.py`, `tests/models/test_dsv41_mono_decode.py`, `tests/models/test_dsv41_mono_layers.py`, `tests/models/test_dsv41_mono_numerics.py` and 16 files; associated commits `4224a633d086`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +2438/-29, 2666 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/kernels/models/amd/test_dsv41_largestep_moe.py` added +569/-0 (569 lines); hunks: -0,0 +1,569; symbols: _routing, _on_gfx942, _flydsl, _rel, touching `_routing, _on_gfx942, _flydsl`; `vllm/models/deepseek_v41/amd/largestep/moe_ug.py` added +283/-0 (283 lines); hunks: -0,0 +1,283; symbols: _w_round_loads, _x_loads, _byte, build_moe_ug, touching `_w_round_loads, _x_loads, _byte`; `vllm/models/deepseek_v41/amd/largestep/moe_down.py` added +241/-0 (241 lines); hunks: -0,0 +1,241; symbols: _w2_tile_loads, _h_loads, build_moe_down, kernel, touching `_w2_tile_loads, _h_loads, build_moe_down`; `tests/models/test_dsv41_mono_numerics.py` modified +213/-2 (215 lines); hunks: -13,9 +13,12; -893,3 +896,211 @@ def test_mono_decode_942_replays(monkeypatch: pytest.Monke...; symbols: test_mono_decode_942_replays, _largestep_hook, _check_largestep_hook, test_largestep_hook_matches_moe, touching `test_mono_decode_942_replays, _largestep_hook, _check_largestep_hook`.
- Code diff details:
  - `tests/kernels/models/amd/test_dsv41_largestep_moe.py` added +569/-0 (569 lines); hunks: -0,0 +1,569; symbols: _routing, _on_gfx942, _flydsl, _rel
  - `vllm/models/deepseek_v41/amd/largestep/moe_ug.py` added +283/-0 (283 lines); hunks: -0,0 +1,283; symbols: _w_round_loads, _x_loads, _byte, build_moe_ug
  - `vllm/models/deepseek_v41/amd/largestep/moe_down.py` added +241/-0 (241 lines); hunks: -0,0 +1,241; symbols: _w2_tile_loads, _h_loads, build_moe_down, kernel
  - `tests/models/test_dsv41_mono_numerics.py` modified +213/-2 (215 lines); hunks: -13,9 +13,12; -893,3 +896,211 @@ def test_mono_decode_942_replays(monkeypatch: pytest.Monke...; symbols: test_mono_decode_942_replays, _largestep_hook, _check_largestep_hook, test_largestep_hook_matches_moe
  - `tests/kernels/models/amd/dsv41_largestep_reference.py` added +209/-0 (209 lines); hunks: -0,0 +1,209; symbols: dequant_fp4, dequant_fp8_blocks, route_fp64, swiglu_fp64
- Key code excerpts:

```diff
diff -- tests/kernels/models/amd/test_dsv41_largestep_moe.py
@@ -0,0 +1,569 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""The gfx942 large-step routed MoE of DeepSeek-V4.1-Flash
+(`vllm/models/deepseek_v41/amd/largestep`), one GPU, one TP rank's share.
+The reference is `dsv41_largestep_reference.py` in this folder: torch only,
+float64, no activation quantization, with the exact values of the MXFP4
diff -- vllm/models/deepseek_v41/amd/largestep/moe_ug.py
@@ -0,0 +1,283 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Routed-MoE stage 1 on gfx942: gate and up of every pick, then SwiGLU, as
+a grouped GEMM. A unit is one pick group (16 picks of one expert) and 16
+intermediate columns, so it reads the expert's 32 weight rows once for 16
+picks. A CTA has 8 waves, each a 640-wide K slice, and the partial sums
diff -- vllm/models/deepseek_v41/amd/largestep/moe_down.py
@@ -0,0 +1,241 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/kernels/models/amd/test_dsv41_largestep_moe.py` added +569/-0; `tests/models/test_dsv41_mono_numerics.py` modified +213/-2; `tests/kernels/models/amd/dsv41_largestep_reference.py` added +209/-0; `tests/models/test_dsv41_mono_layers.py` modified +182/-17
  - runtime: `vllm/models/deepseek_v41/amd/largestep/moe_ug.py` added +283/-0; `vllm/models/deepseek_v41/amd/largestep/moe_down.py` added +241/-0; `vllm/models/deepseek_v41/amd/largestep/moe.py` added +161/-0; `vllm/models/deepseek_v41/amd/largestep/moe_small.py` added +149/-0
- Risk and verification: The selected diff files include tests in `tests/kernels/models/amd/test_dsv41_largestep_moe.py`, `tests/models/test_dsv41_mono_numerics.py`, `tests/kernels/models/amd/dsv41_largestep_reference.py`, `tests/models/test_dsv41_mono_layers.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #71677 - [ROCm] DSv4.1 mono: merge K2(l) + K1(l+1) at TP4

- Link: https://github.com/vllm-project/vllm/pull/71677
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_dsv41_mono_layers.py`, `vllm/models/deepseek_v41/amd/mono_decode.py`; associated commits `c74eab17f1fd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +31/-11, 80 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_dsv41_mono_layers.py` modified +29/-11 (40 lines); hunks: -547,7 +547,7 @@ def _rel(a: torch.Tensor, b: torch.Tensor) -> float:; -562,10 +562,15 @@ def _merged_matches_two_launches(vllm_runner, monkeypatch)...; symbols: _rel, _merged_matches_two_launches, touching `_rel, _merged_matches_two_launches`; `vllm/models/deepseek_v41/amd/mono_decode.py` modified +2/-0 (2 lines); hunks: -81,7 +81,9 @@ def _routed_inter_942() -> int:; symbols: _routed_inter_942, touching `_routed_inter_942`.
- Code diff details:
  - `tests/models/test_dsv41_mono_layers.py` modified +29/-11 (40 lines); hunks: -547,7 +547,7 @@ def _rel(a: torch.Tensor, b: torch.Tensor) -> float:; -562,10 +562,15 @@ def _merged_matches_two_launches(vllm_runner, monkeypatch)...; symbols: _rel, _merged_matches_two_launches
  - `vllm/models/deepseek_v41/amd/mono_decode.py` modified +2/-0 (2 lines); hunks: -81,7 +81,9 @@ def _routed_inter_942() -> int:; symbols: _routed_inter_942
- Key code excerpts:

```diff
diff -- tests/models/test_dsv41_mono_layers.py
@@ -547,7 +547,7 @@ def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
-def _merged_matches_two_launches(vllm_runner, monkeypatch) -> None:
+def _merged_matches_two_launches(vllm_runner, monkeypatch, tp: int = 8) -> None:
@@ -562,10 +562,15 @@ def _merged_matches_two_launches(vllm_runner, monkeypatch) -> None:
-    prompt = torch.randint(1000, 60000, (1000,), generator=g).tolist()
+    # one request, then (TP4 only, which also merges the two-request widths)
+    # two at once: 7 then 14 target rows, 6 then 12 draft rows
diff -- vllm/models/deepseek_v41/amd/mono_decode.py
@@ -81,7 +81,9 @@ def _routed_inter_942() -> int:
+    (4, False): (7, 14),
+    (4, True): (6, 12),
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_dsv41_mono_layers.py` modified +29/-11
  - runtime: `vllm/models/deepseek_v41/amd/mono_decode.py` modified +2/-0
- Risk and verification: The selected diff files include tests in `tests/models/test_dsv41_mono_layers.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #71525 - [ROCm][Perf][DSv4.1] Use MHCPostOp for the DSpark draft's last post-mix

- Link: https://github.com/vllm-project/vllm/pull/71525
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_dsv41_mono_decode.py`, `vllm/models/deepseek_v41/amd/dspark.py`; associated commits `1605530a5dbc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +29/-4, 65 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_dsv41_mono_decode.py` modified +3/-2 (5 lines); hunks: -411,12 +411,13 @@ def _target_replay_layers(monkeypatch, run, events):; symbols: _target_replay_layers, _draft_forward, touching `_target_replay_layers, _draft_forward`; `vllm/models/deepseek_v41/amd/dspark.py` modified +3/-2 (5 lines); hunks: -21,7 +21,6; -223,7 +222,9 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `tests/models/test_dsv41_mono_decode.py` modified +3/-2 (5 lines); hunks: -411,12 +411,13 @@ def _target_replay_layers(monkeypatch, run, events):; symbols: _target_replay_layers, _draft_forward
  - `vllm/models/deepseek_v41/amd/dspark.py` modified +3/-2 (5 lines); hunks: -21,7 +21,6; -223,7 +222,9 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- tests/models/test_dsv41_mono_decode.py
@@ -411,12 +411,13 @@ def _target_replay_layers(monkeypatch, run, events):
-    monkeypatch.setattr(dspark, "mhc_post_torch", _logged(events, "mhc_post"))
+    layers = _layers(events, 1)
+    layers[-1].mhc_post = _logged(events, "mhc_post")
-        layers=_layers(events, 1),
+        layers=layers,
diff -- vllm/models/deepseek_v41/amd/dspark.py
@@ -21,7 +21,6 @@
-from vllm.model_executor.kernels.mhc.torch import mhc_post_torch
@@ -223,7 +222,9 @@ def forward(
-        hidden_states = mhc_post_torch(hidden_states, residual, post_mix, res_mix)
+        hidden_states = self.layers[-1].mhc_post(
+            hidden_states, residual, post_mix, res_mix
+        )
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_dsv41_mono_decode.py` modified +3/-2
  - runtime: `vllm/models/deepseek_v41/amd/dspark.py` modified +3/-2
- Risk and verification: The selected diff files include tests in `tests/models/test_dsv41_mono_decode.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #71560 - [ROCm][Perf][DSv4.1] Build the SWA decode metadata in one or two launches at any batch size on gfx950

- Link: https://github.com/vllm-project/vllm/pull/71560
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/kernels/models/amd/test_dsv41_gfx942_decode_meta.py`, `tests/models/test_dsv41_mono_decode.py`, `tests/v1/attention/test_deepseek_v4_swa_visible.py`, `vllm/models/deepseek_v41/amd/ops/__init__.py`, `vllm/models/deepseek_v41/amd/ops/swa_decode_meta.py` and 6 files; associated commits `45c4f24f9775`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +267/-78, 578 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/ops/swa_decode_meta.py` modified +181/-47 (228 lines); hunks: -1,44 +1,58; -49,6 +63,7 @@ def _decode_swa_meta_kernel(; symbols: _max_rows, _decode_swa_meta_kernel, _decode_swa_ragged_kernel, touching `_max_rows, _decode_swa_meta_kernel, _decode_swa_ragged_kernel`; `tests/models/test_dsv41_mono_decode.py` modified +19/-9 (28 lines); hunks: -952,18 +952,27 @@ def test_rocm_attention_takes_the_gfx942_indexer_with_the_...; -984,6 +993,7 @@ def test_swa_decode_meta_runs_on_cdna3_and_cdna4_with_the_flag(; symbols: test_rocm_attention_takes_the_gfx942_indexer_with_the_flag, test_swa_decode_meta_runs_on_cdna3_and_cdna4_with_the_flag, test_swa_decode_meta_runs_on_gfx950_and_gfx942_with_the_flag, touching `test_rocm_attention_takes_the_gfx942_indexer_with_the_flag, test_swa_decode_meta_runs_on_cdna3_and_cdna4_with_the_flag, test_swa_decode_meta_runs_on_gfx950_and_gfx942_with_the_flag`; `tests/kernels/models/amd/test_dsv41_gfx942_decode_meta.py` modified +16/-9 (25 lines); hunks: -29,13 +29,13; -84,6 +84,7 @@ def _swa_buffers(width, noncausal):; symbols: _swa_case, _swa_buffers, _swa_old_ops, test_swa_decode_meta_matches_vllm_ops, touching `_swa_case, _swa_buffers, _swa_old_ops`; `vllm/models/deepseek_v41/amd/rocm.py` modified +16/-7 (23 lines); hunks: -491,9 +491,9 @@ def get_cudagraph_support(; -512,6 +512,10 @@ def __init__(self, *args, **kwargs):; symbols: get_cudagraph_support, __init__, build, touching `get_cudagraph_support, __init__, build`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/ops/swa_decode_meta.py` modified +181/-47 (228 lines); hunks: -1,44 +1,58; -49,6 +63,7 @@ def _decode_swa_meta_kernel(; symbols: _max_rows, _decode_swa_meta_kernel, _decode_swa_ragged_kernel
  - `tests/models/test_dsv41_mono_decode.py` modified +19/-9 (28 lines); hunks: -952,18 +952,27 @@ def test_rocm_attention_takes_the_gfx942_indexer_with_the_...; -984,6 +993,7 @@ def test_swa_decode_meta_runs_on_cdna3_and_cdna4_with_the_flag(; symbols: test_rocm_attention_takes_the_gfx942_indexer_with_the_flag, test_swa_decode_meta_runs_on_cdna3_and_cdna4_with_the_flag, test_swa_decode_meta_runs_on_gfx950_and_gfx942_with_the_flag
  - `tests/kernels/models/amd/test_dsv41_gfx942_decode_meta.py` modified +16/-9 (25 lines); hunks: -29,13 +29,13; -84,6 +84,7 @@ def _swa_buffers(width, noncausal):; symbols: _swa_case, _swa_buffers, _swa_old_ops, test_swa_decode_meta_matches_vllm_ops
  - `vllm/models/deepseek_v41/amd/rocm.py` modified +16/-7 (23 lines); hunks: -491,9 +491,9 @@ def get_cudagraph_support(; -512,6 +512,10 @@ def __init__(self, *args, **kwargs):; symbols: get_cudagraph_support, __init__, build
  - `vllm/models/deepseek_v41/amd/ops/__init__.py` modified +4/-3 (7 lines); hunks: -10,8 +10,9; -39,7 +40,7 @@ def enabled() -> bool:; symbols: enabled
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/ops/swa_decode_meta.py
@@ -1,44 +1,58 @@
-"""One-launch decode build of the DeepSeek V4.1 SWA metadata on ROCm.
+"""Decode build of the DeepSeek V4.1 SWA metadata on ROCm in one or two launches.
-group, which is 8 times a step for DeepSeek-V4.1-Flash at TP 4. For a decode
-batch that this file does not take, each build launches 8 small kernels:
-torch.ge for is_valid_token, the zero fill of the unused decode_swa_lens,
-_compute_swa_indices_and_lens_kernel, the ragged row count, torch.cumsum, the
diff -- tests/models/test_dsv41_mono_decode.py
@@ -952,18 +952,27 @@ def test_rocm_attention_takes_the_gfx942_indexer_with_the_flag(
-@pytest.mark.parametrize("monokernel", [True, False])
-@pytest.mark.parametrize("cdna", [3, 4])
-def test_swa_decode_meta_runs_on_cdna3_and_cdna4_with_the_flag(
-    monkeypatch, cdna, monokernel
+@pytest.mark.parametrize(
+    "cdna, monokernel, taken",
diff -- tests/kernels/models/amd/test_dsv41_gfx942_decode_meta.py
@@ -29,13 +29,13 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/ops/swa_decode_meta.py` modified +181/-47; `vllm/models/deepseek_v41/amd/rocm.py` modified +16/-7; `vllm/models/deepseek_v41/amd/ops/__init__.py` modified +4/-3
  - tests: `tests/models/test_dsv41_mono_decode.py` modified +19/-9; `tests/kernels/models/amd/test_dsv41_gfx942_decode_meta.py` modified +16/-9; `tests/v1/attention/test_deepseek_v4_swa_visible.py` modified +31/-3
- Risk and verification: The selected diff files include tests in `tests/models/test_dsv41_mono_decode.py`, `tests/kernels/models/amd/test_dsv41_gfx942_decode_meta.py`, `tests/v1/attention/test_deepseek_v4_swa_visible.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #68189 - [Bugfix][ROCm][DSv4.1] Fix online fp8_per_channel on gfx942 with and without --monokernel

- Link: https://github.com/vllm-project/vllm/pull/68189
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_dsv41_mono_decode.py`, `tests/models/test_dsv41_mono_layers.py`, `vllm/models/deepseek_v41/amd/mono_decode.py`, `vllm/models/deepseek_v41/amd/rocm.py`, `vllm/models/deepseek_v41/attention.py`; associated commits `5fb3ca2bb233`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +223/-8, 365 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_dsv41_mono_decode.py` modified +105/-0 (105 lines); hunks: -865,6 +865,36 @@ def test_gfx942_copies_dense_linears_at_load(monkeypatch, m...; -993,6 +1023,81 @@ def test_rocm_attention_takes_the_gfx942_indexer_with_the_...; symbols: test_gfx942_copies_dense_linears_at_load, test_gfx942_copies_the_checkpoint_before_online_requantization, requantize, test_gfx942_reload_writes_the_copies_in_place, touching `test_gfx942_copies_dense_linears_at_load, test_gfx942_copies_the_checkpoint_before_online_requantization, requantize`; `tests/models/test_dsv41_mono_layers.py` modified +47/-2 (49 lines); hunks: -25,9 +25,11; -185,13 +187,31 @@ class RandomWeightLoader(DummyModelLoader):; symbols: RandomWeightLoader, _process_online_quant_layer, fill, load_weights, touching `RandomWeightLoader, _process_online_quant_layer, fill`; `vllm/models/deepseek_v41/amd/mono_decode.py` modified +37/-5 (42 lines); hunks: -254,16 +254,28 @@ def _copy_linear_at_load(linear) -> None:; -298,6 +310,26 @@ def _keep_row_major_at_load(layer: "DeepseekV4DecoderLayer"...; symbols: _copy_linear_at_load, process_weights_after_loading, _keep_row_major_at_load, _requantized_on_cdna4, touching `_copy_linear_at_load, process_weights_after_loading, _keep_row_major_at_load`; `vllm/models/deepseek_v41/amd/rocm.py` modified +27/-0 (27 lines); hunks: -1,6 +1,7; -19,6 +20,7; symbols: DeepseekV41ROCMAiterMLAAttention, _wo_a_quant_config, _indexer_cls, __init__, touching `DeepseekV41ROCMAiterMLAAttention, _wo_a_quant_config, _indexer_cls`.
- Code diff details:
  - `tests/models/test_dsv41_mono_decode.py` modified +105/-0 (105 lines); hunks: -865,6 +865,36 @@ def test_gfx942_copies_dense_linears_at_load(monkeypatch, m...; -993,6 +1023,81 @@ def test_rocm_attention_takes_the_gfx942_indexer_with_the_...; symbols: test_gfx942_copies_dense_linears_at_load, test_gfx942_copies_the_checkpoint_before_online_requantization, requantize, test_gfx942_reload_writes_the_copies_in_place
  - `tests/models/test_dsv41_mono_layers.py` modified +47/-2 (49 lines); hunks: -25,9 +25,11; -185,13 +187,31 @@ class RandomWeightLoader(DummyModelLoader):; symbols: RandomWeightLoader, _process_online_quant_layer, fill, load_weights
  - `vllm/models/deepseek_v41/amd/mono_decode.py` modified +37/-5 (42 lines); hunks: -254,16 +254,28 @@ def _copy_linear_at_load(linear) -> None:; -298,6 +310,26 @@ def _keep_row_major_at_load(layer: "DeepseekV4DecoderLayer"...; symbols: _copy_linear_at_load, process_weights_after_loading, _keep_row_major_at_load, _requantized_on_cdna4
  - `vllm/models/deepseek_v41/amd/rocm.py` modified +27/-0 (27 lines); hunks: -1,6 +1,7; -19,6 +20,7; symbols: DeepseekV41ROCMAiterMLAAttention, _wo_a_quant_config, _indexer_cls, __init__
  - `vllm/models/deepseek_v41/attention.py` modified +7/-1 (8 lines); hunks: -374,6 +374,12 @@ def _indexer_cache_cls(self) -> type["DeepseekV4IndexerCach...; -487,7 +493,7 @@ def __init__(; symbols: _indexer_cache_cls, _wo_a_quant_config, __init__
- Key code excerpts:

```diff
diff -- tests/models/test_dsv41_mono_decode.py
@@ -865,6 +865,36 @@ def test_gfx942_copies_dense_linears_at_load(monkeypatch, make, copied):
+def test_gfx942_copies_the_checkpoint_before_online_requantization(monkeypatch):
+    """With `--quantization-config`, an online method requantizes the MXFP8
+    checkpoint at load and replaces its weights. The kernels read the MXFP8
+    weights, so the copy is made from the checkpoint before the method runs.
+    The layerwise loader runs the method as each layer loads and the model
+    loader calls it again at the end, which keeps the first copies."""
diff -- tests/models/test_dsv41_mono_layers.py
@@ -25,9 +25,11 @@
+import functools
+from unittest.mock import patch
@@ -185,13 +187,31 @@ class RandomWeightLoader(DummyModelLoader):
+    def _process_online_quant_layer(self, layer, info) -> None:
+        """Online quantization (`--quantization-config`) processes a layer as
+        it loads: fill it first, as the checkpoint would."""
diff -- vllm/models/deepseek_v41/amd/mono_decode.py
@@ -254,16 +254,28 @@ def _copy_linear_at_load(linear) -> None:
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_dsv41_mono_decode.py` modified +105/-0; `tests/models/test_dsv41_mono_layers.py` modified +47/-2
  - runtime: `vllm/models/deepseek_v41/amd/mono_decode.py` modified +37/-5; `vllm/models/deepseek_v41/amd/rocm.py` modified +27/-0; `vllm/models/deepseek_v41/attention.py` modified +7/-1
- Risk and verification: The selected diff files include tests in `tests/models/test_dsv41_mono_decode.py`, `tests/models/test_dsv41_mono_layers.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #61962 - [AMD][DSV4.1Flash] Quantize MoE activations to MXFP8 before the MoRI dispatch

- Link: https://github.com/vllm-project/vllm/pull/61962
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v4/amd/model.py`, `vllm/models/deepseek_v4/quant_config.py`, `vllm/models/deepseek_v41/quant_config.py`; associated commits `9ed0408395c9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +653/-15, 901 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v4/quant_config.py` modified +9/-1 (10 lines); hunks: -11,6 +11,9; -224,7 +227,12 @@ def get_quant_method(self, layer, prefix):; symbols: get_quant_method, touching `get_quant_method`; `vllm/models/deepseek_v41/quant_config.py` modified +8/-1 (9 lines); hunks: -16,6 +16,9; -56,7 +59,11 @@ def _mxfp4_moe_method(moe: FusedMoEConfig) -> Mxfp4MoEMethod:; symbols: _mxfp4_moe_method, DeepseekV4FP8Config, touching `_mxfp4_moe_method, DeepseekV4FP8Config`; `vllm/models/deepseek_v4/amd/model.py` modified +3/-1 (4 lines); hunks: -483,7 +483,9 @@ def _get_quant_method(self, prefix, quant_config, moe_config):; symbols: _get_quant_method, prepare_heterogeneous_shared_expert, touching `_get_quant_method, prepare_heterogeneous_shared_expert`.
- Code diff details:
  - `vllm/models/deepseek_v4/quant_config.py` modified +9/-1 (10 lines); hunks: -11,6 +11,9; -224,7 +227,12 @@ def get_quant_method(self, layer, prefix):; symbols: get_quant_method
  - `vllm/models/deepseek_v41/quant_config.py` modified +8/-1 (9 lines); hunks: -16,6 +16,9; -56,7 +59,11 @@ def _mxfp4_moe_method(moe: FusedMoEConfig) -> Mxfp4MoEMethod:; symbols: _mxfp4_moe_method, DeepseekV4FP8Config
  - `vllm/models/deepseek_v4/amd/model.py` modified +3/-1 (4 lines); hunks: -483,7 +483,9 @@ def _get_quant_method(self, prefix, quant_config, moe_config):; symbols: _get_quant_method, prepare_heterogeneous_shared_expert
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v4/quant_config.py
@@ -11,6 +11,9 @@
+from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
+    resolve_default_moe_activation_key,
+)
@@ -224,7 +227,12 @@ def get_quant_method(self, layer, prefix):
-                return Mxfp4MoEMethod(layer.moe_config, activation_key=kMxfp8Dynamic)
+                # The checkpoint does not serialize an activation scheme for
diff -- vllm/models/deepseek_v41/quant_config.py
@@ -16,6 +16,9 @@
+from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
+    resolve_default_moe_activation_key,
+)
@@ -56,7 +59,11 @@ def _mxfp4_moe_method(moe: FusedMoEConfig) -> Mxfp4MoEMethod:
-    return Mxfp4MoEMethod(moe, activation_key=kMxfp8Dynamic)
+    # The checkpoint does not serialize an activation scheme for its experts;
diff -- vllm/models/deepseek_v4/amd/model.py
@@ -483,7 +483,9 @@ def _get_quant_method(self, prefix, quant_config, moe_config):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v4/quant_config.py` modified +9/-1; `vllm/models/deepseek_v41/quant_config.py` modified +8/-1; `vllm/models/deepseek_v4/amd/model.py` modified +3/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v4/quant_config.py`, `vllm/models/deepseek_v41/quant_config.py`, `vllm/models/deepseek_v4/amd/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #71581 - [ROCm][Perf][DSv4.1] DSpark context KV: one stacked WKV GEMM and a KV-only insert

- Link: https://github.com/vllm-project/vllm/pull/71581
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v4/common/spec_decode.py`, `vllm/models/deepseek_v4/nvidia/dspark.py`, `vllm/models/deepseek_v41/amd/dspark.py`, `vllm/models/deepseek_v41/nvidia/dspark.py`; associated commits `da235c991364`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +168/-137, 551 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/dspark.py` modified +46/-63 (109 lines); hunks: -26,7 +26,10; -44,6 +47,10; symbols: __init__, precompute_and_store_context_kv, _insert_context_kv, DSparkDeepseekV4ForCausalLM, touching `__init__, precompute_and_store_context_kv, _insert_context_kv`; `vllm/models/deepseek_v4/common/spec_decode.py` modified +49/-0 (49 lines); hunks: -1,6 +1,17; -12,3 +23,41 @@ def needs_mtp_hidden_buffer(spec_config: SpeculativeConfig |...; symbols: needs_mtp_hidden_buffer, context_wkv_quant_config, duplicate_context_wkv_weights, touching `needs_mtp_hidden_buffer, context_wkv_quant_config, duplicate_context_wkv_weights`; `vllm/models/deepseek_v4/nvidia/dspark.py` modified +9/-40 (49 lines); hunks: -32,9 +32,6; -52,6 +49,10; symbols: _duplicate_context_wkv_weights, DSparkDeepseekV4Model, __init__, load_weights, touching `_duplicate_context_wkv_weights, DSparkDeepseekV4Model, __init__`; `vllm/models/deepseek_v41/nvidia/dspark.py` modified +9/-23 (32 lines); hunks: -34,9 +34,6; -54,7 +51,10; symbols: __init__, load_weights, touching `__init__, load_weights`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/dspark.py` modified +46/-63 (109 lines); hunks: -26,7 +26,10; -44,6 +47,10; symbols: __init__, precompute_and_store_context_kv, _insert_context_kv, DSparkDeepseekV4ForCausalLM
  - `vllm/models/deepseek_v4/common/spec_decode.py` modified +49/-0 (49 lines); hunks: -1,6 +1,17; -12,3 +23,41 @@ def needs_mtp_hidden_buffer(spec_config: SpeculativeConfig |...; symbols: needs_mtp_hidden_buffer, context_wkv_quant_config, duplicate_context_wkv_weights
  - `vllm/models/deepseek_v4/nvidia/dspark.py` modified +9/-40 (49 lines); hunks: -32,9 +32,6; -52,6 +49,10; symbols: _duplicate_context_wkv_weights, DSparkDeepseekV4Model, __init__, load_weights
  - `vllm/models/deepseek_v41/nvidia/dspark.py` modified +9/-23 (32 lines); hunks: -34,9 +34,6; -54,7 +51,10; symbols: __init__, load_weights
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/dspark.py
@@ -26,7 +26,10 @@
-from vllm.model_executor.layers.linear import ReplicatedLinear
+from vllm.model_executor.layers.linear import (
+    MergedColumnParallelLinear,
+    ReplicatedLinear,
+)
@@ -44,6 +47,10 @@
diff -- vllm/models/deepseek_v4/common/spec_decode.py
@@ -1,6 +1,17 @@
+from collections.abc import Iterable
+import regex as re
+import torch
+from vllm.model_executor.layers.quantization import QuantizationConfig
+from vllm.model_executor.layers.quantization.utils.quant_utils import (
+    is_layer_skipped,
diff -- vllm/models/deepseek_v4/nvidia/dspark.py
@@ -32,9 +32,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/dspark.py` modified +46/-63; `vllm/models/deepseek_v4/common/spec_decode.py` modified +49/-0; `vllm/models/deepseek_v4/nvidia/dspark.py` modified +9/-40; `vllm/models/deepseek_v41/nvidia/dspark.py` modified +9/-23
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/amd/dspark.py`, `vllm/models/deepseek_v4/common/spec_decode.py`, `vllm/models/deepseek_v4/nvidia/dspark.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #67560 - [ROCm][DSv4.1] Enable Tensor scale FP8 KV Cache for Sparse MLA of Mono Kernel

- Link: https://github.com/vllm-project/vllm/pull/67560
- Status/date: merged / 2026-12-06
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_dsv41_mono_decode.py`, `tests/models/test_dsv41_mono_numerics.py`, `vllm/models/deepseek_v41/amd/mono/README.md`, `vllm/models/deepseek_v41/amd/mono/attention/back.py`, `vllm/models/deepseek_v41/amd/mono/attention/front.py` and 9 files; associated commits `f7a4f8988459`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +703/-158, 1573 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/mono/attention/back.py` modified +289/-47 (336 lines); hunks: -12,7 +12,8; -38,6 +39,7; symbols: BackBuild, plus, key_rec, stage_split, touching `BackBuild, plus, key_rec`; `vllm/models/deepseek_v41/amd/mono/attention/front.py` modified +92/-50 (142 lines); hunks: -73,6 +73,7; -113,6 +114,9 @@ class FrontBuild:; symbols: FrontBuild, plus, stage_wqkv, stage_qkv, touching `FrontBuild, plus, stage_wqkv`; `tests/models/test_dsv41_mono_numerics.py` modified +102/-28 (130 lines); hunks: -39,6 +39,10; -74,9 +78,12 @@ def _rel(a: torch.Tensor, b: torch.Tensor) -> float:; symbols: _rel, _paged_cache, _write_records, _normed_kv, touching `_rel, _paged_cache, _write_records`; `vllm/models/deepseek_v41/amd/mono_decode.py` modified +64/-18 (82 lines); hunks: -6,7 +6,8; -55,6 +56,7; symbols: _routed_inter_942, _mono_runner, touching `_routed_inter_942, _mono_runner`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/mono/attention/back.py` modified +289/-47 (336 lines); hunks: -12,7 +12,8; -38,6 +39,7; symbols: BackBuild, plus, key_rec, stage_split
  - `vllm/models/deepseek_v41/amd/mono/attention/front.py` modified +92/-50 (142 lines); hunks: -73,6 +73,7; -113,6 +114,9 @@ class FrontBuild:; symbols: FrontBuild, plus, stage_wqkv, stage_qkv
  - `tests/models/test_dsv41_mono_numerics.py` modified +102/-28 (130 lines); hunks: -39,6 +39,10; -74,9 +78,12 @@ def _rel(a: torch.Tensor, b: torch.Tensor) -> float:; symbols: _rel, _paged_cache, _write_records, _normed_kv
  - `vllm/models/deepseek_v41/amd/mono_decode.py` modified +64/-18 (82 lines); hunks: -6,7 +6,8; -55,6 +56,7; symbols: _routed_inter_942, _mono_runner
  - `vllm/models/deepseek_v41/amd/mono/layer.py` modified +50/-4 (54 lines); hunks: -101,6 +101,9 @@ class MonoBuild:; -156,13 +159,20 @@ def _ffn_symbol_params(key: MonoBuild) -> dict:; symbols: MonoBuild, tuned, _ffn_symbol_params, _front_key
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/mono/attention/back.py
@@ -12,7 +12,8 @@
-            (bf16) and its (max, sum) per head, published
+            (bf16) and its (max, sum) per head, published. Over plain fp8
+            rows `stage_split_plain` runs the same unit with fp8 MFMAs.
@@ -38,6 +39,7 @@
+    UNIT_SCALE,
@@ -56,6 +58,7 @@
diff -- vllm/models/deepseek_v41/amd/mono/attention/front.py
@@ -73,6 +73,7 @@
+    PLAIN_ROW,
@@ -113,6 +114,9 @@ class FrontBuild:
+    # plain fp8 KV rows (`plan.PLAIN_ROW`) and fp8 q, instead of fp8_ds_mla
+    # records and bf16 q
+    plain_fp8_kv: bool = False
@@ -312,8 +316,9 @@ def stage_wqkv(c, task, part, ops, t0, n, live, settle=False):
diff -- tests/models/test_dsv41_mono_numerics.py
@@ -39,6 +39,10 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/mono/attention/back.py` modified +289/-47; `vllm/models/deepseek_v41/amd/mono/attention/front.py` modified +92/-50; `vllm/models/deepseek_v41/amd/mono_decode.py` modified +64/-18; `vllm/models/deepseek_v41/amd/mono/layer.py` modified +50/-4; `vllm/models/deepseek_v41/amd/mono/runner.py` modified +45/-6; `vllm/models/deepseek_v41/amd/mono/README.md` modified +10/-2
  - tests: `tests/models/test_dsv41_mono_numerics.py` modified +102/-28; `tests/models/test_dsv41_mono_decode.py` modified +41/-2
- Risk and verification: The selected diff files include tests in `tests/models/test_dsv41_mono_numerics.py`, `tests/models/test_dsv41_mono_decode.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #69415 - [ROCm][Feat] Initial support for amd-kernels integration and add routes for DeepSeek-V4.1-Flash DEP8 path

- Link: https://github.com/vllm-project/vllm/pull/69415
- Status/date: merged / 2026-12-07
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/deepseek_v41/amd/test_amd_kernels_routes.py`, `tests/models/deepseek_v41/amd/test_amd_kernels_routes_gpu.py`, `vllm/models/deepseek_v4/amd/mega_moe.py`, `vllm/models/deepseek_v4/amd/model.py`, `vllm/models/deepseek_v41/amd/akr_attn.py` and 20 files; associated commits `890899c762a4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 30 files, +4035/-74, 4662 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/akr_mhc.py` added +588/-0 (588 lines); hunks: -0,0 +1,588; symbols: SeamCarry, Step, attached_codes, attach_codes, touching `SeamCarry, Step, attached_codes`; `tests/models/deepseek_v41/amd/test_amd_kernels_routes_gpu.py` added +556/-0 (556 lines); hunks: -0,0 +1,556; symbols: _entries_available, _aiter_enabled, cos, vllm_config, touching `_entries_available, _aiter_enabled, cos`; `vllm/models/deepseek_v41/amd/akr_attn.py` added +361/-0 (361 lines); hunks: -0,0 +1,361; symbols: LayerState, __init__, CompressorState, create, touching `LayerState, __init__, CompressorState`; `vllm/models/deepseek_v41/amd/akr_moe.py` added +290/-0 (290 lines); hunks: -0,0 +1,290; symbols: shared_plan, shared_takes_codes, router_topk, SharedExpert, touching `shared_plan, shared_takes_codes, router_topk`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/akr_mhc.py` added +588/-0 (588 lines); hunks: -0,0 +1,588; symbols: SeamCarry, Step, attached_codes, attach_codes
  - `tests/models/deepseek_v41/amd/test_amd_kernels_routes_gpu.py` added +556/-0 (556 lines); hunks: -0,0 +1,556; symbols: _entries_available, _aiter_enabled, cos, vllm_config
  - `vllm/models/deepseek_v41/amd/akr_attn.py` added +361/-0 (361 lines); hunks: -0,0 +1,361; symbols: LayerState, __init__, CompressorState, create
  - `vllm/models/deepseek_v41/amd/akr_moe.py` added +290/-0 (290 lines); hunks: -0,0 +1,290; symbols: shared_plan, shared_takes_codes, router_topk, SharedExpert
  - `vllm/models/deepseek_v41/amd/akr_indexer.py` added +233/-0 (233 lines); hunks: -0,0 +1,233; symbols: IndexerState, __init__, Buffers, scores_for
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/akr_mhc.py
@@ -0,0 +1,588 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""DeepSeek-V4.1 mHC routes on amd_kernels (hidden 5120, 4 streams).
+- `mhc_seam`: post-mix of the previous sublayer + pre-mix, Sinkhorn and
+  RMSNorm of the next one, in place of the AITER mega-mHC seam
+  (`norm.mhc_post_pre_rmsnorm`). It also emits
diff -- tests/models/deepseek_v41/amd/test_amd_kernels_routes_gpu.py
@@ -0,0 +1,556 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""DeepSeek-V4.1 amd_kernels routes against the stock vLLM path they replace,
+on one gfx950 GPU: the router, the shared expert and the mHC seam, at row
+counts inside and outside each route's range, eager and under graph replay.
+These check the glue (argument order, layouts, fallbacks) through the
diff -- vllm/models/deepseek_v41/amd/akr_attn.py
@@ -0,0 +1,361 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/akr_mhc.py` added +588/-0; `vllm/models/deepseek_v41/amd/akr_attn.py` added +361/-0; `vllm/models/deepseek_v41/amd/akr_moe.py` added +290/-0; `vllm/models/deepseek_v41/amd/akr_indexer.py` added +233/-0; `vllm/models/deepseek_v41/amd/model.py` modified +199/-28; `vllm/models/deepseek_v41/amd/akr_mla.py` added +196/-0
  - tests: `tests/models/deepseek_v41/amd/test_amd_kernels_routes_gpu.py` added +556/-0
- Risk and verification: The selected diff files include tests in `tests/models/deepseek_v41/amd/test_amd_kernels_routes_gpu.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #72441 - [ROCm][DSv4.1] Import amd_kernels in akr_experts.post_load only when a layer needs it

- Status/date: merged / 2026-12-07T12:32:11Z

On ROCm, calling the V4.1 expert post-load hook for a draft without an eligible MegaMoE layer could import the optional AMD kernel package before finding there was no work. This broke a draft route regression in a test image without that package. The one-file patch moves the import past the eligibility scan and empty-list return.

```python
from amd_kernels.moe import fused_ep_expert_weights, prepare_expert_parallel
```

A target with no eligible layer still marks the fused_ep8 route unavailable. An empty draft leaves the target route intact. Eligible layers still need the package, prepared weights and an expert-parallel context keyed by the first layer's geometry. Verify all three paths when interpreting a startup failure. This changes optional dependency loading; the expert kernel and collective ordering are unchanged. [Full diff, 22 lines in akr_experts.py, +2/−2](https://github.com/vllm-project/vllm/pull/72441/files) · [Eligibility and context setup](https://github.com/vllm-project/vllm/blob/ea1e6f65f2fec8acafa150f4bea697fbee75bb61/vllm/models/deepseek_v41/amd/akr_experts.py#L68-L119).

### PR #72065 - [ROCm][DSv4.1] Cache compiled launchers in gfx942 large-step MoE

- Status/date: merged / 2026-12-07T19:06:46Z

The gfx942 large-step MoE eager path repeatedly compiled its FlyDSL launchers. Route sorting, input quantization, up/gate, hidden quantization, down and combination through the compiled-call cache. The kernel test checks all six launcher objects have a cached callable after running. Compare first-step compile time and later eager steps separately.

`_run_compiled(self.sort, ids.data_ptr(), p, tab, cnt, st)` · [Changed source: `vllm/models/deepseek_v41/amd/largestep/moe.py`](https://github.com/vllm-project/vllm/blob/8c6e63b067f247263b97460e6f39be51e8b44d78/vllm/models/deepseek_v41/amd/largestep/moe.py) · [Full patch, 65 lines, 2 files, +15/−6](https://github.com/vllm-project/vllm/pull/72065/files)

### PR #68124 - [ROCm][Perf][DSv4.1] Mono: tuned K1/K2 for every compress ratio at TP2

- Link: https://github.com/vllm-project/vllm/pull/68124
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_dsv41_mono_numerics.py`, `vllm/models/deepseek_v41/amd/mono/README.md`, `vllm/models/deepseek_v41/amd/mono/layer.py`, `vllm/models/deepseek_v41/amd/mono/runner.py`; associated commits `4fe6dfb8f0f1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +36/-20, 120 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_dsv41_mono_numerics.py` modified +19/-8 (27 lines); hunks: -351,7 +351,7 @@ def _check_layers(rank: int, tp: int, device, plain_fp8_kv:...; -439,9 +439,10 @@ def moe_out(x):; symbols: _check_layers, moe_out, top6, touching `_check_layers, moe_out, top6`; `vllm/models/deepseek_v41/amd/mono/README.md` modified +9/-8 (17 lines); hunks: -28,14 +28,15 @@ new, reading vLLM's KV records and weights as loaded.; `vllm/models/deepseek_v41/amd/mono/layer.py` modified +7/-4 (11 lines); hunks: -104,17 +104,20 @@ class MonoBuild:; symbols: MonoBuild, tuned, touching `MonoBuild, tuned`; `vllm/models/deepseek_v41/amd/mono/runner.py` modified +1/-0 (1 lines); hunks: -428,6 +428,7 @@ def ffn_kernel(self, tokens: int, experts: int, topk: int):; symbols: ffn_kernel, touching `ffn_kernel`.
- Code diff details:
  - `tests/models/test_dsv41_mono_numerics.py` modified +19/-8 (27 lines); hunks: -351,7 +351,7 @@ def _check_layers(rank: int, tp: int, device, plain_fp8_kv:...; -439,9 +439,10 @@ def moe_out(x):; symbols: _check_layers, moe_out, top6
  - `vllm/models/deepseek_v41/amd/mono/README.md` modified +9/-8 (17 lines); hunks: -28,14 +28,15 @@ new, reading vLLM's KV records and weights as loaded.
  - `vllm/models/deepseek_v41/amd/mono/layer.py` modified +7/-4 (11 lines); hunks: -104,17 +104,20 @@ class MonoBuild:; symbols: MonoBuild, tuned
  - `vllm/models/deepseek_v41/amd/mono/runner.py` modified +1/-0 (1 lines); hunks: -428,6 +428,7 @@ def ffn_kernel(self, tokens: int, experts: int, topk: int):; symbols: ffn_kernel
- Key code excerpts:

```diff
diff -- tests/models/test_dsv41_mono_numerics.py
@@ -351,7 +351,7 @@ def _check_layers(rank: int, tp: int, device, plain_fp8_kv: bool = False) -> Non
-    from vllm.models.deepseek_v41.amd.mono.layer import scratch_layout
+    from vllm.models.deepseek_v41.amd.mono.layer import MonoBuild, scratch_layout
@@ -439,9 +439,10 @@ def moe_out(x):
-    # the tuned builds' reference (``MonoBuild.generic``): at TP2 the ratio-2
-    # steps take the tuned paths, 12 rows the small-width ones, 36 a partial
-    # last token tile; their outputs must match the generic builds' bit for bit.
diff -- vllm/models/deepseek_v41/amd/mono/README.md
@@ -28,14 +28,15 @@ new, reading vLLM's KV records and weights as loaded.
-- Tuned builds (`MonoBuild.tuned`): the target's compress-ratio-2 layers at TP2
-  on gfx950 compile paths tuned for those step widths, bit-exact against the
-  generic code that every other build compiles unchanged; they have a scratch
-  layout of their own. At TP4 and TP8 every layer's K1 (the DSpark draft's too)
-  takes its tuned paths (`MonoBuild.tuned_front`), and so does the FFN seam of
-  K2 and of the FFN launch (`MonoBuild.tuned_seam`, on the generic layout).
diff -- vllm/models/deepseek_v41/amd/mono/layer.py
@@ -104,17 +104,20 @@ class MonoBuild:
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_dsv41_mono_numerics.py` modified +19/-8
  - runtime: `vllm/models/deepseek_v41/amd/mono/README.md` modified +9/-8; `vllm/models/deepseek_v41/amd/mono/layer.py` modified +7/-4; `vllm/models/deepseek_v41/amd/mono/runner.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/models/test_dsv41_mono_numerics.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #72621 - [ROCm][Bugfix][DSv4.1] Keep the amd_kernels indexer route's skip_decode within its own call

- Link: https://github.com/vllm-project/vllm/pull/72621
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/deepseek_v41/amd/test_amd_kernels_routes.py`, `vllm/models/deepseek_v41/amd/rocm.py`; associated commits `36b0fd4d9409`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +49/-18, 92 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/rocm.py` modified +24/-18 (42 lines); hunks: -1154,24 +1154,30 @@ def _sparse_indexer_and_attn(; symbols: _sparse_indexer_and_attn, _split_qkv_and_norm, touching `_sparse_indexer_and_attn, _split_qkv_and_norm`; `tests/models/deepseek_v41/amd/test_amd_kernels_routes.py` modified +25/-0 (25 lines); hunks: -16,13 +16,15; -163,3 +165,26 @@ def test_prefill_warmup_sizes():; symbols: test_prefill_warmup_sizes, test_indexer_route_skip_decode_ends_with_its_call, dispatch, touching `test_prefill_warmup_sizes, test_indexer_route_skip_decode_ends_with_its_call, dispatch`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/rocm.py` modified +24/-18 (42 lines); hunks: -1154,24 +1154,30 @@ def _sparse_indexer_and_attn(; symbols: _sparse_indexer_and_attn, _split_qkv_and_norm
  - `tests/models/deepseek_v41/amd/test_amd_kernels_routes.py` modified +25/-0 (25 lines); hunks: -16,13 +16,15; -163,3 +165,26 @@ def test_prefill_warmup_sizes():; symbols: test_prefill_warmup_sizes, test_indexer_route_skip_decode_ends_with_its_call, dispatch
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/rocm.py
@@ -1154,24 +1154,30 @@ def _sparse_indexer_and_attn(
-        if (
-            self.akr is not None
-            and index_q is not None
-            and not akr_indexer.dispatch(self, index_q, index_q_scale, index_weights)
-        ):
-            # amd_kernels route `indexer` (indexer.mxfp4_indexer_topk) did
diff -- tests/models/deepseek_v41/amd/test_amd_kernels_routes.py
@@ -16,13 +16,15 @@
+    akr_indexer,
+from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterMLAAttention
@@ -163,3 +165,26 @@ def test_prefill_warmup_sizes():
+def test_indexer_route_skip_decode_ends_with_its_call(monkeypatch):
+    cls = DeepseekV41ROCMAiterMLAAttention
+    op = types.SimpleNamespace(skip_decode=False)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/rocm.py` modified +24/-18
  - tests: `tests/models/deepseek_v41/amd/test_amd_kernels_routes.py` modified +25/-0
- Risk and verification: The selected diff files include tests in `tests/models/deepseek_v41/amd/test_amd_kernels_routes.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #72155 - [ROCm][Tests] Harden the DSv41 decode kernel tests and run them on MI355

- Link: https://github.com/vllm-project/vllm/pull/72155
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/kernels/models/amd/test_dsv41_gfx942_fused_markov.py`, `tests/models/test_dsv41_mono_numerics.py`; associated commits `087f3bfe3867`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +116/-42, 226 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_dsv41_mono_numerics.py` modified +35/-35 (70 lines); hunks: -43,7 +43,9; -63,6 +65,31 @@ def _on_gfx942() -> bool:; symbols: _on_gfx942, _replay_skewed, _cos, step, touching `_on_gfx942, _replay_skewed, _cos`; `tests/kernels/models/amd/test_dsv41_gfx942_fused_markov.py` modified +36/-7 (43 lines); hunks: -4,10 +4,11; -29,7 +30,7; symbols: _set_gate, _speculator, test_fused_markov_matches_vllm_loop, test_fused_markov_row_limit, touching `_set_gate, _speculator, test_fused_markov_matches_vllm_loop`.
- Code diff details:
  - `tests/models/test_dsv41_mono_numerics.py` modified +35/-35 (70 lines); hunks: -43,7 +43,9; -63,6 +65,31 @@ def _on_gfx942() -> bool:; symbols: _on_gfx942, _replay_skewed, _cos, step
  - `tests/kernels/models/amd/test_dsv41_gfx942_fused_markov.py` modified +36/-7 (43 lines); hunks: -4,10 +4,11; -29,7 +30,7; symbols: _set_gate, _speculator, test_fused_markov_matches_vllm_loop, test_fused_markov_row_limit
- Key code excerpts:

```diff
diff -- tests/models/test_dsv41_mono_numerics.py
@@ -43,7 +43,9 @@
-REPLAYS = 300
+REPLAYS = int(os.environ.get("DSV41_MONO_REPLAYS", "300"))
+# The largest delay of a rank, in torch.cuda._sleep cycles.
+MAX_SKEW_CYCLES = 200_000
@@ -63,6 +65,31 @@ def _on_gfx942() -> bool:
+def _replay_skewed(steps, rank: int, tp: int) -> None:
diff -- tests/kernels/models/amd/test_dsv41_gfx942_fused_markov.py
@@ -4,10 +4,11 @@
-state, for 1 and 2 requests at temperatures 0, 0.6 and 1.0. vLLM's bias is
-the server's GEMV (rocm_unquantized_gemm). The fused launch adds the bias's
-256 products in another order, so a bias value can differ in its last bf16
-bit, and then a draft token can differ. That changes only what the draft
+state, for 1 and 2 requests at temperatures 0, 0.6 and 1.0, and at the
+architecture's row limit, one row past which the fused launch must decline.
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_dsv41_mono_numerics.py` modified +35/-35; `tests/kernels/models/amd/test_dsv41_gfx942_fused_markov.py` modified +36/-7
- Risk and verification: The selected diff files include tests in `tests/models/test_dsv41_mono_numerics.py`, `tests/kernels/models/amd/test_dsv41_gfx942_fused_markov.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #72023 - [ROCm][Perf][DSv4.1] Faster DSv4.1 mono decode: fp8_e4m3 KV, merged K2+K1, K2 seam, DSpark draft fusions, step glue and fused LM head

- Link: https://github.com/vllm-project/vllm/pull/72023
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v41_pcp.py`, `tests/models/test_dsv41_mono_decode.py`, `tests/models/test_dsv41_mono_layers.py`, `tests/models/test_dsv41_mono_numerics.py`, `vllm/models/deepseek_v41/amd/dspark.py` and 33 files; associated commits `b624cae81f5d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 35 files, +4571/-385, 6361 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/mono/lm_head/kernels.py` added +586/-0 (586 lines); hunks: -0,0 +1,586; symbols: StopIds, __init__, args, _launch, touching `StopIds, __init__, args`; `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +424/-19 (443 lines); hunks: -2,7 +2,8; -240,6 +241,12 @@ def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, i...; symbols: scratch_layout, stage_ug, stage_ug_tile, ug_epilogue, touching `scratch_layout, stage_ug, stage_ug_tile`; `vllm/models/deepseek_v41/amd/mono/draft_head.py` added +438/-0 (438 lines); hunks: -0,0 +1,438; symbols: push_to_peers, _order_key, _tile_best, _markov_head_kernel, touching `push_to_peers, _order_key, _tile_best`; `vllm/models/deepseek_v41/amd/mono/attention/back.py` modified +284/-78 (362 lines); hunks: -27,6 +27,7; -81,6 +82,7; symbols: BackBuild, plus, await_flags, key_rec, touching `BackBuild, plus, await_flags`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/mono/lm_head/kernels.py` added +586/-0 (586 lines); hunks: -0,0 +1,586; symbols: StopIds, __init__, args, _launch
  - `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +424/-19 (443 lines); hunks: -2,7 +2,8; -240,6 +241,12 @@ def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, i...; symbols: scratch_layout, stage_ug, stage_ug_tile, ug_epilogue
  - `vllm/models/deepseek_v41/amd/mono/draft_head.py` added +438/-0 (438 lines); hunks: -0,0 +1,438; symbols: push_to_peers, _order_key, _tile_best, _markov_head_kernel
  - `vllm/models/deepseek_v41/amd/mono/attention/back.py` modified +284/-78 (362 lines); hunks: -27,6 +27,7; -81,6 +82,7; symbols: BackBuild, plus, await_flags, key_rec
  - `tests/models/test_dsv41_mono_decode.py` modified +328/-3 (331 lines); hunks: -217,7 +217,7 @@ class Compressor:; -250,6 +250,160 @@ def insert_cache(self, *args):; symbols: Compressor, __call__, insert_cache, _Fork
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v41/amd/mono/lm_head/kernels.py
@@ -0,0 +1,586 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Triton kernels of the fused LM head / sampling / verify path of the
+DeepSeek-V4.1 mono decode.
+`local_pick` reduces each (row, split) of a rank's vocab shard to W = 4 + 3 R int32
+words: max z = logit / T, sum exp(z - max), max logit, its id, then score, id and
diff -- vllm/models/deepseek_v41/amd/mono/stages/moe.py
@@ -2,7 +2,8 @@
-# atom/models/deepseek_v41/mono/kernels/moe.py
+# atom/models/deepseek_v41/mono/kernels/moe.py; the down stage by queue units
+# (`run_down_y`) from 0d1da623 kernels/moe.py
@@ -240,6 +241,12 @@ def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, int]]:
+    if rs.down_y:
+        # down by queue units: the unit queue, DY [pick][HIDDEN] and SDO
diff -- vllm/models/deepseek_v41/amd/mono/draft_head.py
@@ -0,0 +1,438 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/mono/lm_head/kernels.py` added +586/-0; `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +424/-19; `vllm/models/deepseek_v41/amd/mono/draft_head.py` added +438/-0; `vllm/models/deepseek_v41/amd/mono/attention/back.py` modified +284/-78; `vllm/models/deepseek_v41/amd/mono/lm_head/head.py` added +329/-0; `vllm/models/deepseek_v41/amd/mono/swa_group_meta.py` added +290/-0
  - tests: `tests/models/test_dsv41_mono_decode.py` modified +328/-3; `tests/models/test_dsv41_mono_layers.py` modified +233/-97
- Risk and verification: The selected diff files include tests in `tests/models/test_dsv41_mono_decode.py`, `tests/models/test_dsv41_mono_layers.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #72131 - [PP] Send sequence-parallel shards between stages for DeepSeek-V3.2/V4/V4.1, MiniMax-M3 and Step5

- Status/date: merged / 2026-12-08T01:25:01Z

With pipeline and sequence parallelism together, later PP stages could process residuals with the wrong row ownership. The NVIDIA implementations now handle shard creation at the appropriate stages, size intermediates accordingly and gather at final boundaries, including auxiliary hidden taps. Compare PP/TP output on padded token counts and with speculative taps enabled.

`packed = sp_all_gather(torch.cat(aux_hidden_states, dim=-1))` · [Changed source: `vllm/models/minimax_m3/nvidia/model.py`](https://github.com/vllm-project/vllm/blob/52c991bb36283d6303f00d8cbea034c57d0eb0ab/vllm/models/minimax_m3/nvidia/model.py) · [Full patch, 382 lines, 6 files, +73/−54](https://github.com/vllm-project/vllm/pull/72131/files)

### PR #72383 - [ROCm][Perf][DSv4.1] Support EPLB initial placement for static mode and add expert placement plan for DeepSeek-V4.1-Flash

- Link: https://github.com/vllm-project/vllm/pull/72383
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/deepseek_v41/amd/data/expert_counts_agentx_c1024.npz`, `tests/models/deepseek_v41/amd/test_expert_placement.py`, `vllm/models/deepseek_v4/amd/mega_moe.py`, `vllm/models/deepseek_v4/amd/model.py`, `vllm/models/deepseek_v41/amd/expert_counts.py` and 8 files; associated commits `4255fc93be75`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 27 files, +1794/-76, 2392 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/deepseek_v41/amd/test_expert_placement.py` added +342/-0 (342 lines); hunks: -0,0 +1,342; symbols: _experts, test_aiter_profile_keyed_on_aiter_slots, test_shipped_plan_resolves_and_fits, test_megamoe_loader_places_replicas, touching `_experts, test_aiter_profile_keyed_on_aiter_slots, test_shipped_plan_resolves_and_fits`; `vllm/models/deepseek_v41/amd/expert_placement_plan.py` added +311/-0 (311 lines); hunks: -0,0 +1,311; symbols: default_draft_slots, load_counts, _normalise, objectives, touching `default_draft_slots, load_counts, _normalise`; `vllm/models/deepseek_v41/amd/expert_counts.py` added +288/-0 (288 lines); hunks: -0,0 +1,288; symbols: _count_kernel, _State, __init__, configure, touching `_count_kernel, _State, __init__`; `vllm/models/deepseek_v4/amd/mega_moe.py` modified +74/-3 (77 lines); hunks: -2,16 +2,20; -27,6 +31,8; symbols: _append_shared_expert_kernel, _eplb_place_experts_kernel, _register_aiter_profile, DeepseekV4AiterMegaMoEExperts, touching `_append_shared_expert_kernel, _eplb_place_experts_kernel, _register_aiter_profile`.
- Code diff details:
  - `tests/models/deepseek_v41/amd/test_expert_placement.py` added +342/-0 (342 lines); hunks: -0,0 +1,342; symbols: _experts, test_aiter_profile_keyed_on_aiter_slots, test_shipped_plan_resolves_and_fits, test_megamoe_loader_places_replicas
  - `vllm/models/deepseek_v41/amd/expert_placement_plan.py` added +311/-0 (311 lines); hunks: -0,0 +1,311; symbols: default_draft_slots, load_counts, _normalise, objectives
  - `vllm/models/deepseek_v41/amd/expert_counts.py` added +288/-0 (288 lines); hunks: -0,0 +1,288; symbols: _count_kernel, _State, __init__, configure
  - `vllm/models/deepseek_v4/amd/mega_moe.py` modified +74/-3 (77 lines); hunks: -2,16 +2,20; -27,6 +31,8; symbols: _append_shared_expert_kernel, _eplb_place_experts_kernel, _register_aiter_profile, DeepseekV4AiterMegaMoEExperts
  - `vllm/models/deepseek_v4/amd/model.py` modified +21/-0 (21 lines); hunks: -8,6 +8,7; -20,6 +21,7; symbols: _validate_aiter_mega_moe_config, _initial_placement_row, DeepseekV4MoE, __init__
- Key code excerpts:

```diff
diff -- tests/models/deepseek_v41/amd/test_expert_placement.py
@@ -0,0 +1,342 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""DeepSeek-V4.1's EPLB initial placement on the AITER MegaMoE experts: the
+shipped plan, the MegaMoE loader placing replicas, the AITER profile
+registration, the planner that made the shipped plan and the opt-in
+expert-load counting that feeds it. CPU, except the counting kernel test."""
diff -- vllm/models/deepseek_v41/amd/expert_placement_plan.py
@@ -0,0 +1,311 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Expert placement planner for `EPLBConfig.initial_placement` (DeepSeek-V4.1
+MegaMoE experts on EP8). CPU only; not used at runtime.
+Input: the routed-expert counts of a serving run, `expert_counts_dp<r>.npz` of
+every DP rank (`VLLM_DSV41_EXPERT_COUNTS=<dir>`, `expert_counts`) or any npz
diff -- vllm/models/deepseek_v41/amd/expert_counts.py
@@ -0,0 +1,288 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/deepseek_v41/amd/test_expert_placement.py` added +342/-0; `tests/models/deepseek_v41/amd/data/expert_counts_agentx_c1024.npz` added +0/-0
  - runtime: `vllm/models/deepseek_v41/amd/expert_placement_plan.py` added +311/-0; `vllm/models/deepseek_v41/amd/expert_counts.py` added +288/-0; `vllm/models/deepseek_v4/amd/mega_moe.py` modified +74/-3; `vllm/models/deepseek_v4/amd/model.py` modified +21/-0; `vllm/models/deepseek_v41/amd/model.py` modified +14/-0; `vllm/models/deepseek_v41/amd/vl_model.py` modified +1/-3
- Risk and verification: The selected diff files include tests in `tests/models/deepseek_v41/amd/test_expert_placement.py`, `tests/models/deepseek_v41/amd/data/expert_counts_agentx_c1024.npz`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #72941 - [ROCm][Docs] DeepSeek-V4.1-Flash: MI300X and MI325X AgentX presets from InferenceX #5046 and #5395

- Link: https://github.com/vllm-project/vllm/pull/72941
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; associated commits `090fad9329d3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +31/-8, 146 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +31/-8 (39 lines); hunks: -1088,7 +1088,7 @@ presets:; -1110,6 +1110,7 @@ presets:.
- Code diff details:
  - `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +31/-8 (39 lines); hunks: -1088,7 +1088,7 @@ presets:; -1110,6 +1110,7 @@ presets:
- Key code excerpts:

```diff
diff -- recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml
@@ -1088,7 +1088,7 @@ presets:
-    image: "vllm/vllm-openai-rocm:nightly-rocm100-edad8b03c5285a1c12e7e4f83c1af709b319a01b@sha256:009169c114af5b15e25eddc808afb3c1fc3f12c94e746472b16f39fcf39cd716"
+    image: "vllm/vllm-openai-rocm:nightly-rocm101-f07ca06331e194be6b7ef56504f38a0f258535ee@sha256:9568bcda8769922d290d1f7430213e2cccf9dcd0f7cabc7c9e72135ca4d0656a"
@@ -1110,6 +1110,7 @@ presets:
+      FLYDSL_RUNTIME_CACHE_DIR: "/root/.cache/flydsl"
@@ -1122,42 +1123,36 @@ presets:
-        remove_args: ["--monokernel"]
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +31/-8
- Risk and verification: The matched documentation or recipe is in `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #72408 - [ROCm][CI] Trim the amd-kernels route tests for DeepSeek-V4.1-Flash and run them in CI

- Link: https://github.com/vllm-project/vllm/pull/72408
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/deepseek_v41/amd/test_amd_kernels_routes.py`; associated commits `f24e97640356`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +475/-630, 1244 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/deepseek_v41/amd/test_amd_kernels_routes.py` modified +454/-62 (516 lines); hunks: -1,9 +1,14; -18,15 +23,20; symbols: set_routes, test_warmup_switch_stays_out_of_compile_hash, test_off_routes_need_no_amd_kernels, test_prerequisites, touching `set_routes, test_warmup_switch_stays_out_of_compile_hash, test_off_routes_need_no_amd_kernels`; `tests/model_executor/test_amd_kernels_routes.py` modified +6/-5 (11 lines); hunks: -64,18 +64,19 @@ def test_fail_takes_out_the_route_and_its_dependents(routes,...; symbols: test_fail_takes_out_the_route_and_its_dependents, test_covered, test_config_parses_and_hashes, touching `test_fail_takes_out_the_route_and_its_dependents, test_covered, test_config_parses_and_hashes`.
- Code diff details:
  - `tests/models/deepseek_v41/amd/test_amd_kernels_routes.py` modified +454/-62 (516 lines); hunks: -1,9 +1,14; -18,15 +23,20; symbols: set_routes, test_warmup_switch_stays_out_of_compile_hash, test_off_routes_need_no_amd_kernels, test_prerequisites
  - `tests/model_executor/test_amd_kernels_routes.py` modified +6/-5 (11 lines); hunks: -64,18 +64,19 @@ def test_fail_takes_out_the_route_and_its_dependents(routes,...; symbols: test_fail_takes_out_the_route_and_its_dependents, test_covered, test_config_parses_and_hashes
- Key code excerpts:

```diff
diff -- tests/models/deepseek_v41/amd/test_amd_kernels_routes.py
@@ -1,9 +1,14 @@
-"""Route selection and per-call dispatch of DeepSeek-V4.1's amd_kernels routes.
+"""DeepSeek-V4.1's amd_kernels routes.
-CPU only: these guard the decisions that must agree across ranks or across
-the target and draft models, not the kernels."""
+Host: route selection and the per-call decisions that must agree across ranks
+or across the target and draft models. GPU (one gfx950): each route against
diff -- tests/model_executor/test_amd_kernels_routes.py
@@ -64,18 +64,19 @@ def test_fail_takes_out_the_route_and_its_dependents(routes, monkeypatch):
-def test_covered():
-    assert akr.covered("op", None)
-    assert not akr.covered("op", "op: no kernel for n=1")
+    # the warm-up switch changes no compiled graph
+    warm = AmdKernelsConfig(prefill_warmup=False)
+    assert warm.compile_factors() == AmdKernelsConfig().compile_factors()
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/deepseek_v41/amd/test_amd_kernels_routes.py` modified +454/-62; `tests/model_executor/test_amd_kernels_routes.py` modified +6/-5
- Risk and verification: The selected diff files include tests in `tests/models/deepseek_v41/amd/test_amd_kernels_routes.py`, `tests/model_executor/test_amd_kernels_routes.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #71891 - [Recipe][ROCm] DeepSeek-V4.1-Flash MI355X AgentX PD disaggregation over Mooncake (main nightly)

- Link: https://github.com/vllm-project/vllm/pull/71891
- Status/date: merged / 2026-12-12
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; associated commits `94c3c763297f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +276/-2, 306 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +276/-2 (278 lines); hunks: -5,7 +5,7 @@ meta:; -392,7 +392,8 @@ strategy_overrides:; symbols: of, touching `of`.
- Code diff details:
  - `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +276/-2 (278 lines); hunks: -5,7 +5,7 @@ meta:; -392,7 +392,8 @@ strategy_overrides:; symbols: of
- Key code excerpts:

```diff
diff -- recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml
@@ -5,7 +5,7 @@ meta:
-  date_updated: 2026-11-30
+  date_updated: 2026-12-10
@@ -392,7 +392,8 @@ strategy_overrides:
-    # GB300's DEP2 prefill + DEP16/DEP32 decode is the gb300_agentx_pd preset.
+    # GB300's DEP2 prefill + DEP16/DEP32 decode is the gb300_agentx_pd preset;
+    # MI355X's DEP2 prefill + DEP8 decode over Mooncake is mi355x_agentx_pd.
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +276/-2
- Risk and verification: The matched documentation or recipe is in `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #74276 - [Recipe] DeepSeek-V4.1-Flash: add the 1214 checkpoint as an opt-in variant

- Link: https://github.com/vllm-project/vllm/pull/74276
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; associated commits `3c1f1a8afc11`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +54/-23, 198 patch lines available.

- `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +54/-23 (77 lines); hunks: -5,7 +5,7 @@ meta:; -189,6 +189,24 @@ variants:

```diff
diff -- recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml
@@ -5,7 +5,7 @@ meta:
-  date_updated: 2026-12-10
+  date_updated: 2026-12-14
@@ -189,6 +189,24 @@ variants:
+  fp8_1214:
+    # 2026-12-14 weight refresh, opt-in for now: the vllm-ascend overlay pins its
+    # 950DT serve flags (--served-model-name ...-1017) and default preset on
```

### PR #61746 - [Feature][DSv4.1][NIXL] Enable PCP Prefill with NIXL P/D

- Link: https://github.com/vllm-project/vllm/pull/61746
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v41_pcp.py`, `vllm/models/deepseek_v41/nvidia/model.py`; associated commits `4e5493d6657c`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +66/-2, 106 patch lines available.

- `tests/models/test_deepseek_v41_pcp.py` modified +41/-0 (41 lines); hunks: -7,6 +7,7; -300,6 +301,46 @@ def test_pcp_rejects_speculation_other_than_fixed_length_ds...; symbols: test_pcp_rejects_speculation_other_than_fixed_length_dspark, test_pcp_nixl_pull_config, _rocm_pcp_config
- `vllm/models/deepseek_v41/nvidia/model.py` modified +25/-2 (27 lines); hunks: -223,6 +223,29 @@ def forward_unfinalized(; -877,7 +900,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: forward_unfinalized, _validate_pcp_kv_transfer, _select_dsv4_attn_cls, for

```diff
diff -- tests/models/test_deepseek_v41_pcp.py
@@ -7,6 +7,7 @@
+from vllm.config import KVTransferConfig
@@ -300,6 +301,46 @@ def test_pcp_rejects_speculation_other_than_fixed_length_dspark(method, adaptive
+@pytest.mark.parametrize(
+    "overrides,pp_size,error",
+    [
+        ({}, 1, None),
diff -- vllm/models/deepseek_v41/nvidia/model.py
@@ -223,6 +223,29 @@ def forward_unfinalized(
+def _validate_pcp_kv_transfer(vllm_config: VllmConfig) -> None:
+    parallel_config = vllm_config.parallel_config
+    kv_transfer_config = vllm_config.kv_transfer_config
+    if parallel_config.prefill_context_parallel_size <= 1 or kv_transfer_config is None:
+        return
+    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
```

### PR #74531 - [ROCm][Perf][DSv4.1] Let the DSpark draft MoE layers join EPLB on ROCm

- Link: https://github.com/vllm-project/vllm/pull/74531
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/amd/dspark.py`; associated commits `cd30695add40`
- Generated inventory (not a manual audit): GitHub files API, 5 files, +23/-14, 101 patch lines available.

- `vllm/models/deepseek_v41/amd/dspark.py` modified +14/-1 (15 lines); hunks: -48,6 +48,7; -56,7 +57,9; symbols: _insert_context_kv, DSparkDeepseekV4ForCausalLM, __init__, set_moe_parameters

```diff
diff -- vllm/models/deepseek_v41/amd/dspark.py
@@ -48,6 +48,7 @@
+from vllm.models.deepseek_v4.common.eplb_util import collect_moe_layers
@@ -56,7 +57,9 @@
+    DeepseekV4MixtureOfExperts,
+    DeepseekV4MoE,
@@ -358,7 +361,7 @@ def _insert_context_kv(
-class DSparkDeepseekV4ForCausalLM(nn.Module):
```

### PR #71505 - [ROCm][Perf][DSv4.1] Mono: TP4/TP8 decode seam mailbox, fused LM-head tail and step glue

- Link: https://github.com/vllm-project/vllm/pull/71505
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_dsv41_mono_head_merged.py`, `tests/models/test_dsv41_mono_layers.py`, `tests/models/test_dsv41_mono_step_glue.py`, `vllm/models/deepseek_v41/amd/model_state.py`, `vllm/models/deepseek_v41/amd/mono/README.md` and 22 files; associated commits `ba1a4f28d5e4`
- Generated inventory (not a manual audit): GitHub files API, 32 files, +2841/-153, 3821 patch lines available.

- `vllm/models/deepseek_v41/amd/mono/lm_head/merged.py` added +509/-0 (509 lines); hunks: -0,0 +1,509; symbols: supported, _poll_load, _f32_key, _pick_push_kernel
- `tests/models/test_dsv41_mono_step_glue.py` added +345/-0 (345 lines); hunks: -0,0 +1,345; symbols: _on_cdna4, _full, _SwaBuilder, _SwaMetadata
- `tests/models/test_dsv41_mono_head_merged.py` added +310/-0 (310 lines); hunks: -0,0 +1,310; symbols: _on_cdna4, _make_batch, _local_logits, _stock_verify
- `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +240/-13 (253 lines); hunks: -105,7 +105,13; -137,7 +143,11; symbols: scratch_layout, put_mxfp8_group_vllm, router_task_weights, stage_router
- `vllm/models/deepseek_v41/amd/mono/layer.py` modified +232/-12 (244 lines); hunks: -14,7 +14,9; -29,6 +31,7; symbols: _reread_cached, run, MonoBuild, tuned
- `vllm/models/deepseek_v41/amd/mono/draft_swa_meta.py` added +211/-0 (211 lines); hunks: -0,0 +1,211; symbols: _draft_swa_groups_kernel, _launch, _takes, _tail
- `vllm/models/deepseek_v41/amd/mono/draft_prepare.py` added +202/-0 (202 lines); hunks: -0,0 +1,202; symbols: _prepare_dflash_inputs_groups_kernel, prepare_groups
- `vllm/models/deepseek_v41/amd/mono/common/numa.py` added +140/-0 (140 lines); hunks: -0,0 +1,140; symbols: _getreg_xcc, _wait_eq, _build, kprobe

```diff
diff -- vllm/models/deepseek_v41/amd/mono/lm_head/merged.py
@@ -0,0 +1,509 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""The tail of the mono LM head in two launches.
+Without this module the fused head (`head.py`) runs, after the LM head GEMM,
+six launches: `local_pick`, a copy of its words into the all-gather's buffer,
+the all-gather, `verify`, the runner's draft counts and `post_update`. Here:
diff -- tests/models/test_dsv41_mono_step_glue.py
@@ -0,0 +1,345 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""The DeepSeek-V4.1 mono step-glue launches on CDNA4 against the launches they
+replace, bit for bit over every tensor they write:
+- `draft_swa_meta`: the DSpark draft's non-causal SWA metadata of all groups in
+  one launch, against `compute_token_to_req_indices` and
diff -- tests/models/test_dsv41_mono_head_merged.py
@@ -0,0 +1,310 @@
```

### PR #74682 - [Bugfix][ROCm][DeepSeek-V4.1] Fix the QX8B scratch test on gfx942

- Link: https://github.com/vllm-project/vllm/pull/74682
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_dsv41_mono_decode.py`; associated commits `585040b5c97e`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +3/-1, 12 patch lines available.

- `tests/models/test_dsv41_mono_decode.py` modified +3/-1 (4 lines); hunks: -353,8 +353,10 @@ def test_index_consumer_has_one_chain(select):; symbols: test_index_consumer_has_one_chain, test_index_qx_bytes_sit_last_in_the_scratch

```diff
diff -- tests/models/test_dsv41_mono_decode.py
@@ -353,8 +353,10 @@ def test_index_consumer_has_one_chain(select):
-    from vllm.models.deepseek_v41.amd.mono.layer import scratch_layout
+    from vllm.models.deepseek_v41.amd.mono.layer import GFX942, scratch_layout
+    if GFX942:
+        pytest.skip("QX8B is gfx950-only")
```

### PR #74662 - [CI][ROCm][DSv4.1] Fix flaky mono decode layers test on MI355 by widening the tie band

- Link: https://github.com/vllm-project/vllm/pull/74662
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_dsv41_mono_layers.py`; associated commits `52dc1da31b29`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +1/-2, 10 patch lines available.

- `tests/models/test_dsv41_mono_layers.py` modified +1/-2 (3 lines); hunks: -619,8 +619,7 @@ def _decode(; symbols: _decode

```diff
diff -- tests/models/test_dsv41_mono_layers.py
@@ -619,8 +619,7 @@ def _decode(
-            # a wider tie band where the inputs differ more
-            tie = 1e-2 if arch == "gfx942" or kv == "fp8_e4m3" else 5e-3
+            tie = 1e-2
```

### PR #74478 - [Feature][DSv4.1] Enable PCP with Mooncake P/D on CUDA

- Link: https://github.com/vllm-project/vllm/pull/74478
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v41_pcp.py`, `vllm/models/deepseek_v41/nvidia/model.py`; associated commits `b304f64bc40c`
- Generated inventory (not a manual audit): GitHub files API, 4 files, +95/-20, 194 patch lines available.

- `tests/models/test_deepseek_v41_pcp.py` modified +49/-8 (57 lines); hunks: -302,25 +302,34 @@ def test_pcp_rejects_speculation_other_than_fixed_length_d...; -333,6 +342,7 @@ def test_pcp_nixl_pull_config(default_vllm_config, overrides...; symbols: test_pcp_rejects_speculation_other_than_fixed_length_dspark, test_pcp_nixl_pull_config
- `vllm/models/deepseek_v41/nvidia/model.py` modified +19/-9 (28 lines); hunks: -229,20 +229,30 @@ def _validate_pcp_kv_transfer(vllm_config: VllmConfig) ->...; symbols: _validate_pcp_kv_transfer

```diff
diff -- tests/models/test_deepseek_v41_pcp.py
@@ -302,25 +302,34 @@ def test_pcp_rejects_speculation_other_than_fixed_length_dspark(method, adaptive
-    "overrides,pp_size,error",
+    "overrides,pp_size,is_cuda,error",
-        ({}, 1, None),
-        ({"kv_connector": "NixlConnector"}, 1, None),
+        ({}, 1, True, None),
+        ({"kv_connector": "NixlConnector"}, 1, True, None),
diff -- vllm/models/deepseek_v41/nvidia/model.py
@@ -229,20 +229,30 @@ def _validate_pcp_kv_transfer(vllm_config: VllmConfig) -> None:
-    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
-    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import NixlPullConnector
-        kv_transfer_config.kv_connector_module_path is not None
+        not current_platform.is_cuda()
-        or KVConnectorFactory.get_connector_class(kv_transfer_config)
-        is not NixlPullConnector
```

### PR #74797 - [Recipe][ROCm] DeepSeek-V4.1-Flash: MI355X AgentX presets on the main nightly (InferenceX #5603)

- Link: https://github.com/vllm-project/vllm/pull/74797
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; associated commits `e6722ee298fe`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +112/-163, 460 patch lines available.

- `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +112/-163 (275 lines); hunks: -5,7 +5,7 @@ meta:; -229,7 +229,7 @@ compatible_strategies:

```diff
diff -- recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml
@@ -5,7 +5,7 @@ meta:
-  date_updated: 2026-12-14
+  date_updated: 2026-12-16
@@ -229,7 +229,7 @@ compatible_strategies:
-  # MI355X, attention DP2: the AgentX DP preset (mi355x_agentx_dp).
+  # MI355X, attention DP2 (vllm-project/vllm#67378), measured in InferenceX #5195.
@@ -1456,26 +1456,23 @@ presets:
```

### PR #74658 - [Model][DSv4.1] Restore the stock path on SM90

- Link: https://github.com/vllm-project/vllm/pull/74658
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/deepseek_v41/nvidia/specialized_decode/hopper/test_selection.py`, `tests/models/deepseek_v41/nvidia/specialized_decode/test_metadata_graph_state.py`, `tests/models/deepseek_v41/nvidia/test_mhc_dispatch.py`, `tests/models/deepseek_v41/nvidia/test_quantization.py`, `vllm/models/deepseek_v41/nvidia/dspark.py` and 10 files; associated commits `f0e05adc6fa3`
- Generated inventory (not a manual audit): GitHub files API, 14 files, +99/-597, 1093 patch lines available.

- `vllm/models/deepseek_v41/nvidia/ops/mhc.py` modified +8/-100 (108 lines); hunks: -66,31 +66,16 @@ def supports_mhc_overlap(vllm_config: VllmConfig) -> bool:; -99,7 +84,7 @@ def use_ampere_mhc() -> bool:; symbols: supports_mhc_overlap, ampere_mhc_max_tokens, use_ampere_mhc, supports_ampere_mhc_overlap
- `tests/models/deepseek_v41/nvidia/test_mhc_dispatch.py` modified +9/-68 (77 lines); hunks: -1,11 +1,10; -37,7 +36,7 @@ def set_capability(value: int, cuda: bool = True) -> None:; symbols: set_capability, test_ampere_mhc_max_tokens, test_boundary_rows, takes
- `vllm/models/deepseek_v41/nvidia/quantization.py` modified +20/-37 (57 lines); hunks: -5,13 +5,12; -23,8 +22,6; symbols: mxfp8_linear_as_bf16, apply, MarlinMxfp4MoEMethod, __init__
- `tests/models/deepseek_v41/nvidia/test_quantization.py` modified +8/-48 (56 lines); hunks: -24,58 +24,18 @@ def _platform(capability):; -102,7 +62,7 @@ def create_weights(self, layer, *args, **kwargs):; symbols: _platform, test_mxfp8_linear_as_bf16, test_mxfp8_linear_method_is_stock_at_sm90_tp1, test_mxfp8_linear_method_is_stock_at_sm90
- `vllm/models/deepseek_v41/nvidia/model.py` modified +11/-21 (32 lines); hunks: -134,7 +134,6; -177,7 +176,7 @@ def defer_finalize(self) -> None:; symbols: defer_finalize, _select_dsv4_attn_cls, __init__
- `tests/models/deepseek_v41/nvidia/specialized_decode/hopper/test_selection.py` modified +15/-8 (23 lines); hunks: -1,7 +1,7; -16,30 +16,37; symbols: _config, sm90, test_sm90_takes_the_hopper_layer
- `vllm/models/deepseek_v41/nvidia/dspark.py` modified +9/-10 (19 lines); hunks: -79,7 +79,6; -143,17 +142,17 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/columns.py` modified +7/-11 (18 lines); hunks: -1,7 +1,6; -16,8 +15,7; symbols: supports_column_gathers

```diff
diff -- vllm/models/deepseek_v41/nvidia/ops/mhc.py
@@ -66,31 +66,16 @@ def supports_mhc_overlap(vllm_config: VllmConfig) -> bool:
-# SM90 runs the same kernels up to this many rows, with the coefficients on
-# CUDA cores (see ``_uses_mma``): on H100 at TP8 with five draft tokens they
-# beat the stock boundary, whose projection runs on DeepGEMM's tensor-core
-# kernel, at 48 rows and lost from 96.
-SM90_MHC_MAX_TOKENS = 48
-# The fused all-reduce is one-shot, as FlashInfer's MNNVL one-shot kernel,
diff -- tests/models/deepseek_v41/nvidia/test_mhc_dispatch.py
@@ -1,11 +1,10 @@
-of them on SM80, those of up to `SM90_MHC_MAX_TOKENS` rows on SM90, none
-elsewhere; which deployments fuse the TP all-reduce into the boundaries, and
-up to how many rows on SM90; which SM80 deployments reduce at the boundaries
-with the two-shot kernel, and up to how many rows, with the MoE's top-k
-reduction where the MoE leaves it open."""
+of them on SM80, none elsewhere; which deployments fuse the TP all-reduce
diff -- vllm/models/deepseek_v41/nvidia/quantization.py
@@ -5,13 +5,12 @@
```

### PR #73132 - [ROCm][Perf][DSv4.1] Mono: merge K2(l) + K1(l+1) at TP2

- Link: https://github.com/vllm-project/vllm/pull/73132
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_dsv41_mono_layers.py`, `vllm/models/deepseek_v41/amd/mono/README.md`, `vllm/models/deepseek_v41/amd/mono_decode.py`; associated commits `90cf2537c60d`
- Generated inventory (not a manual audit): GitHub files API, 3 files, +12/-8, 49 patch lines available.

- `tests/models/test_dsv41_mono_layers.py` modified +9/-7 (16 lines); hunks: -741,9 +741,10 @@ def _merged_matches_two_launches(; -922,11 +923,12 @@ def matching(mono_outs, ref_outs) -> set[tuple[int, int]]:; symbols: _merged_matches_two_launches, matching
- `vllm/models/deepseek_v41/amd/mono/README.md` modified +2/-1 (3 lines); hunks: -73,7 +73,8 @@ new, reading vLLM's KV records and weights as loaded.
- `vllm/models/deepseek_v41/amd/mono_decode.py` modified +1/-0 (1 lines); hunks: -94,6 +94,7 @@ def _merge_widths(draft: bool) -> tuple[int, ...]:; symbols: _merge_widths

```diff
diff -- tests/models/test_dsv41_mono_layers.py
@@ -741,9 +741,10 @@ def _merged_matches_two_launches(
-    # 34 target boundaries and 2 draft ones a merge width, two widths
+    # 34 target boundaries and 2 draft ones a merge width, two widths; at TP2
+    # the draft's layers do not merge
-        assert r["merged"] == [68, 4], r["merged"]
+        assert r["merged"] == [68, 0 if tp == 2 else 4], r["merged"]
@@ -922,11 +923,12 @@ def matching(mono_outs, ref_outs) -> set[tuple[int, int]]:
diff -- vllm/models/deepseek_v41/amd/mono/README.md
@@ -73,7 +73,8 @@ new, reading vLLM's KV records and weights as loaded.
-layers; `mono_decode.MERGE_WIDTHS`, TP4 and TP8): the K2 body without its
+layers; `mono_decode.MERGE_WIDTHS`, TP4 and TP8; at TP2 the target's layers at
+1..4 requests): the K2 body without its
diff -- vllm/models/deepseek_v41/amd/mono_decode.py
@@ -94,6 +94,7 @@ def _merge_widths(draft: bool) -> tuple[int, ...]:
+MERGE_WIDTHS[(2, False)] = (6, 12, 18, 24)
```

### PR #74951 - [Bugfix][Frontend] Preserve DeepSeek V4.1 grounding tokens in replayed tool arguments

- Link: https://github.com/vllm-project/vllm/pull/74951
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/chat/src/renderer/deepseek_v41/tests.rs`, `tests/tokenizers_/test_deepseek_v41.py`, `vllm/tokenizers/deepseek_v41.py`; associated commits `8d681637ea60`
- Generated inventory (not a manual audit): GitHub files API, 4 files, +39/-14, 128 patch lines available.

- `tests/tokenizers_/test_deepseek_v41.py` modified +16/-2 (18 lines); hunks: -711,6 +711,11 @@ def _tool_reference_case(value):; -734,8 +739,17 @@ def _tool_reference_case(value):; symbols: _tool_reference_case, test_reserved_tokens_in_text_are_plain_text, render
- `vllm/tokenizers/deepseek_v41.py` modified +7/-5 (12 lines); hunks: -30,9 +30,10; -135,13 +136,14 @@ def _normalize_messages(; symbols: _normalize_messages
- `rust/src/chat/src/renderer/deepseek_v41/tests.rs` modified +5/-3 (8 lines); hunks: -220,7 +220,9 @@ fn drop_thinking_keeps_current_turn_across_tool_results() {; -345,8 +347,8 @@ fn client_special_token_spellings_encode_as_plain_text() {

```diff
diff -- tests/tokenizers_/test_deepseek_v41.py
@@ -711,6 +711,11 @@ def _tool_reference_case(value):
+    # A non-string value is rendered as JSON, with its strings inside.
+    "arguments_json": lambda v: (
+        _tool_turn(tool_call("f", json.dumps({"x": [v]}))),
+        None,
+    ),
@@ -734,8 +739,17 @@ def _tool_reference_case(value):
diff -- vllm/tokenizers/deepseek_v41.py
@@ -30,9 +30,10 @@
-# As in deepseek-recipe, the only special tokens that assistant content and
-# reasoning content can contain are the grounding tokens; every other added
-# token there is plain text.
+# The only special tokens that assistant content, reasoning content, and tool
+# call arguments can contain are the grounding tokens; every other added token
+# there is plain text. deepseek-recipe keeps them in content and reasoning only;
diff -- rust/src/chat/src/renderer/deepseek_v41/tests.rs
@@ -220,7 +220,9 @@ fn drop_thinking_keeps_current_turn_across_tool_results() {
```

### PR #64364 - [Perf][DSv4.1] Improve the TP4 concurrency-1 specialized decode

- Link: https://github.com/vllm-project/vllm/pull/64364
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/deepseek_v41/nvidia/specialized_decode/test_decode_topk.py`, `tests/models/deepseek_v41/nvidia/specialized_decode/test_sparse_mla_cute.py`, `vllm/models/deepseek_v41/common/ops/query_quant.py`, `vllm/models/deepseek_v41/nvidia/ops/cute_dsl/all_reduce_mhc.py`, `vllm/models/deepseek_v41/nvidia/specialized_decode/AGENTS.md` and 18 files; associated commits `b5ee5b17587c`
- Generated inventory (not a manual audit): GitHub files API, 22 files, +2749/-260, 4183 patch lines available.

- `vllm/models/deepseek_v41/nvidia/specialized_decode/attention/sparse_mla_cute.py` modified +895/-78 (973 lines); hunks: -49,10 +49,28; -63,6 +81,7; symbols: QRope, LocalIndices, _sdesc, ld_global_s32
- `vllm/models/deepseek_v41/nvidia/specialized_decode/attention/sparse_topk_small.cu` added +490/-0 (490 lines); hunks: -0,0 +1,490
- `vllm/models/deepseek_v41/nvidia/specialized_decode/attention/step.py` modified +209/-33 (242 lines); hunks: -23,9 +23,17; -40,8 +48,12; symbols: __init__, _norm_fused, run
- `vllm/models/deepseek_v41/nvidia/specialized_decode/attention/sparse_mla.py` modified +218/-12 (230 lines); hunks: -21,6 +21,13; -37,11 +44,18; symbols: lookup, fork_all, peek, join
- `tests/models/deepseek_v41/nvidia/specialized_decode/test_sparse_mla_cute.py` modified +179/-0 (179 lines); hunks: -9,14 +9,27; -184,3 +197,169 @@ def test_index_rows_wider_than_the_table() -> None:; symbols: test_index_rows_wider_than_the_table, test_q_rope_split_matches_the_fused_insert_bitwise, test_local_indices_match_the_built_table_bitwise
- `vllm/models/deepseek_v41/nvidia/specialized_decode/attention/indexer.py` modified +117/-13 (130 lines); hunks: -30,13 +30,19; -63,6 +69,7; symbols: row_shard_rows, DecodeRowsPlan, decode_rows, _decode_rows
- `vllm/models/deepseek_v41/nvidia/ops/cute_dsl/all_reduce_mhc.py` modified +87/-38 (125 lines); hunks: -331,6 +331,7 @@ def __init__(; -365,6 +366,9 @@ def __init__(; symbols: __init__, smem_size_in_bytes, kernel
- `vllm/models/deepseek_v41/common/ops/query_quant.py` modified +105/-5 (110 lines); hunks: -1,6 +1,8; -33,7 +35,47 @@ def mxfp8_scale_bytes(tokens: int, width: int) -> int:; symbols: mxfp8_scale_bytes, KVCacheInsert, _gptj_rope, _q_kv_norm_quant_kernel

```diff
diff -- vllm/models/deepseek_v41/nvidia/specialized_decode/attention/sparse_mla_cute.py
@@ -49,10 +49,28 @@
-Synchronization. The kernel reads the sinks (weights) before its grid
-dependency wait and everything else after it, and lets its dependents launch
-once its S MMAs are issued (programmatic dependent launch). Masked columns
-gather zeros and score -inf.
+Synchronization. The kernel issues the loads no earlier kernel of the step
+writes (the sinks and, with `QRope`, the query scale and the token's
diff -- vllm/models/deepseek_v41/nvidia/specialized_decode/attention/sparse_topk_small.cu
@@ -0,0 +1,490 @@
+// SPDX-License-Identifier: Apache-2.0
+// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+//
+// Adapted from SGLang (Apache-2.0):
+// https://github.com/sgl-project/sglang/blob/656331295619a4d0267b40b7da0b5cd5b549fcbc/python/sglang/kernels/jit/csrc/deepseek_v4/topk_bf16_small.cuh
+// which adapts DeepSelect's init-window select
diff -- vllm/models/deepseek_v41/nvidia/specialized_decode/attention/step.py
@@ -23,9 +23,17 @@
```

### PR #74922 - [ROCm][Perf][DSv4.1] Mono: faster TP8 decode layer on gfx942 (MI300X)

- Link: https://github.com/vllm-project/vllm/pull/74922
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/kernels/models/amd/test_dsv41_largestep_moe.py`, `tests/kernels/models/amd/test_dsv41_mono_gfx942.py`, `tests/models/test_dsv41_mono_decode.py`, `tests/models/test_dsv41_mono_numerics.py`, `vllm/models/deepseek_v41/amd/largestep/moe.py` and 21 files; associated commits `bf26f0df638c`
- Generated inventory (not a manual audit): GitHub files API, 21 files, +6391/-290, 8424 patch lines available.

- `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +1467/-32 (1499 lines); hunks: -46,13 +46,22; -88,6 +97,7; symbols: scratch_layout, peer_bytes, stage_router, router_sq_ctas
- `tests/kernels/models/amd/test_dsv41_mono_gfx942.py` modified +1405/-43 (1448 lines); hunks: -14,6 +14,11; -55,17 +60,27 @@ def _on_gfx942() -> bool:; symbols: _on_gfx942, test_entry_seam_matches_torch, _build_gemv, U
- `vllm/models/deepseek_v41/amd/mono/attention/back.py` modified +978/-18 (996 lines); hunks: -31,23 +31,28; -63,14 +68,26; symbols: BackBuild, plus, p_row, publish
- `vllm/models/deepseek_v41/amd/mono/stages/seam.py` modified +564/-15 (579 lines); hunks: -32,6 +32,7; -48,6 +49,8; symbols: dense_pair, rs_peer_bytes, ag_peer_bytes, rs_pair
- `vllm/models/deepseek_v41/amd/mono/layer.py` modified +460/-46 (506 lines); hunks: -36,21 +36,32; -80,6 +91,7; symbols: MonoBuild, __post_init__, fast, tuned
- `tests/models/test_dsv41_mono_numerics.py` modified +456/-37 (493 lines); hunks: -18,9 +18,12; -52,6 +55,51; symbols: _on_cdna4, _decode_step, slot, _random_moe
- `vllm/models/deepseek_v41/amd/mono/attention/front.py` modified +421/-22 (443 lines); hunks: -39,6 +39,7; -60,9 +61,19; symbols: publish, publish_pairs, await_flags, abs_bits
- `vllm/models/deepseek_v41/amd/mono/weights942.py` modified +126/-5 (131 lines); hunks: -27,7 +27,28; -95,16 +116,17 @@ def linear_copy(w: torch.Tensor, scale: torch.Tensor):; symbols: folded, ocp_from_dequant, linear_copy, moe_copies

```diff
diff -- vllm/models/deepseek_v41/amd/mono/stages/moe.py
@@ -46,13 +46,22 @@
+from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
+from flydsl._mlir.dialects import arith, llvm
+    FOLD_MANT,
+    FOLD_T0,
+    FOLD_T1,
+    acc_scaled,
diff -- tests/kernels/models/amd/test_dsv41_mono_gfx942.py
@@ -14,6 +14,11 @@
+  fast forms the functions that the fast build (TP8 on an MI300X) uses in
+             place of main's, against main's on the same
+             inputs: the MXFP8 of a 32-group, the integer bf16 rounding, the
+             attention's PV operand, the route with its table, the down
+             stage's factor over the codes and a sum handed between lanes.
@@ -55,17 +60,27 @@ def _on_gfx942() -> bool:
diff -- vllm/models/deepseek_v41/amd/mono/attention/back.py
@@ -31,23 +31,28 @@
```

### PR #75493 - [Rust Frontend] Render DeepSeek V4 and V4.1 developer messages as deepseek-recipe does

- Link: https://github.com/vllm-project/vllm/pull/75493
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/chat/src/renderer/deepseek_v4/fixtures/test_output_developer_tools.txt`, `rust/src/chat/src/renderer/deepseek_v4/tests.rs`, `rust/src/chat/src/renderer/deepseek_v41/fixtures/test_output_developer_tools.txt`, `rust/src/chat/src/renderer/deepseek_v41/tests.rs`; associated commits `4bbd036282fb`
- Generated inventory (not a manual audit): GitHub files API, 5 files, +462/-231, 978 patch lines available.

- `rust/src/chat/src/renderer/deepseek_v41/tests.rs` modified +201/-9 (210 lines); hunks: -20,7 +20,7 @@ use crate::renderer::test_utils::{; -145,7 +145,7 @@ fn media_order_follows_reordered_tool_results() {
- `rust/src/chat/src/renderer/deepseek_v4/tests.rs` modified +133/-63 (196 lines); hunks: -22,7 +22,7 @@ use crate::renderer::test_utils::{; -91,15 +91,17 @@ fn renders_v4_fixture_2_multi_turn_drop_thinking() {
- `rust/src/chat/src/renderer/deepseek_v4/fixtures/test_output_developer_tools.txt` modified +4/-2 (6 lines); hunks: -1,4 +1,4; -25,4 +25,6 @@ Otherwise, output directly after with tool calls or final resp...
- `rust/src/chat/src/renderer/deepseek_v41/fixtures/test_output_developer_tools.txt` modified +1/-1 (2 lines); hunks: -1,6 +1,6

```diff
diff -- rust/src/chat/src/renderer/deepseek_v41/tests.rs
@@ -20,7 +20,7 @@ use crate::renderer::test_utils::{
-    ChatContent, ChatContentPart, ChatMessage, ChatRequest, GenerationPromptMode,
+    ChatContent, ChatContentPart, ChatMessage, ChatRequest, ChatTool, GenerationPromptMode,
@@ -145,7 +145,7 @@ fn media_order_follows_reordered_tool_results() {
-fn media_order_excludes_dropped_historical_developer_content() {
+fn media_order_includes_historical_developer_content() {
@@ -159,8 +159,99 @@ fn media_order_excludes_dropped_historical_developer_content() {
diff -- rust/src/chat/src/renderer/deepseek_v4/tests.rs
@@ -22,7 +22,7 @@ use crate::renderer::test_utils::{
-    ChatContentPart, ChatMessage, ChatRequest, ChatTool, ChatToolChoice, GenerationPromptMode,
+    ChatContentPart, ChatMessage, ChatRequest, ChatToolChoice, GenerationPromptMode,
@@ -91,15 +91,17 @@ fn renders_v4_fixture_2_multi_turn_drop_thinking() {
-fn renders_developer_tools_like_hf_python() {
+fn renders_developer_tools_like_deepseek_recipe() {
+/// V4 has no developer turn: as deepseek-recipe, a developer message is user
diff -- rust/src/chat/src/renderer/deepseek_v4/fixtures/test_output_developer_tools.txt
@@ -1,4 +1,4 @@
```

### PR #75666 - [CI][ROCm][DSv4.1] Fix flaky merged-launch check on MI355 with a reproducible top-k

- Link: https://github.com/vllm-project/vllm/pull/75666
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_dsv41_mono_layers.py`; associated commits `1bd35fc709cc`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +20/-0, 49 patch lines available.

- `tests/models/test_dsv41_mono_layers.py` modified +20/-0 (20 lines); hunks: -479,6 +479,7 @@ def _patch_merge_ab() -> None:; -490,6 +491,7 @@ def _patch_merge_ab() -> None:; symbols: _patch_merge_ab, merges_unless_off, serial_unless_on, reproducible_topk

```diff
diff -- tests/models/test_dsv41_mono_layers.py
@@ -479,6 +479,7 @@ def _patch_merge_ab() -> None:
+    from vllm.v1.attention.ops import rocm_paged_mxfp4_indexer as px
@@ -490,6 +491,7 @@ def _patch_merge_ab() -> None:
+    kernel_topk, kernel_compact_topk = px._topk, px._compact_topk
@@ -503,14 +505,32 @@ def serial_unless_on(attn):
+    def reproducible_topk(logits, lengths, out, k, step_rows=None):
+        # Of the logits equal to the k-th largest, the kernels keep the ones
```

### PR #73133 - [ROCm][Perf][DSv4.1] Opt-in FP8 target LM head shared with the DSpark

- Link: https://github.com/vllm-project/vllm/pull/73133
- Status/date: merged / 2026-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/amd/model.py`; associated commits `c44f88106587`
- Generated inventory (not a manual audit): GitHub files API, 7 files, +135/-11, 276 patch lines available.

- `vllm/models/deepseek_v41/amd/model.py` modified +10/-5 (15 lines); hunks: -1703,6 +1703,8 @@ class DeepseekV41LLMForCausalLM(; -1765,23 +1767,26 @@ def set_moe_parameters(self) -> None:; symbols: DeepseekV41LLMForCausalLM, __init__, set_moe_parameters, embed_input_ids

```diff
diff -- vllm/models/deepseek_v41/amd/model.py
@@ -1703,6 +1703,8 @@ class DeepseekV41LLMForCausalLM(
+    quantized_lm_head: ParallelLMHead | None = None
@@ -1765,23 +1767,26 @@ def set_moe_parameters(self) -> None:
+    def use_quantized_lm_head(self, head: ParallelLMHead) -> None:
+        object.__setattr__(self, "quantized_lm_head", head)
+        head = self.quantized_lm_head or self.lm_head
-        logits = akr_draft.lm_head_logits(
```

### PR #76078 - [Recipe][ROCm] DeepSeek-V4.1-Flash: MI355X AgentX DEP8 to 1280 with lpt_2d EPLB and Router 0.1.18.1 (InferenceX #5416)

- Link: https://github.com/vllm-project/vllm/pull/76078
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`; associated commits `a1b3ddb89685`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +62/-36, 199 patch lines available.

- `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` modified +62/-36 (98 lines); hunks: -5,7 +5,7 @@ meta:; -1456,7 +1456,7 @@ presets:

```diff
diff -- recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml
@@ -5,7 +5,7 @@ meta:
-  date_updated: 2026-12-16
+  date_updated: 2026-12-21
@@ -1456,7 +1456,7 @@ presets:
-  # MI355X: the single-node vLLM AgentX lanes of SemiAnalysisAI/InferenceX#5603,
+  # MI355X: the single-node vLLM AgentX lanes of SemiAnalysisAI/InferenceX#5416,
@@ -1470,9 +1470,9 @@ presets:
```

### PR #75188 - [ROCm][Perf][DSv4.1] Vectorize the MegaMoE EPLB expert placement kernel over top-k

- Link: https://github.com/vllm-project/vllm/pull/75188
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_deepseek_v4_aiter_mega_moe.py`, `vllm/models/deepseek_v4/amd/mega_moe.py`; associated commits `ef9f40679a9f`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +40/-27, 136 patch lines available.

- `vllm/models/deepseek_v4/amd/mega_moe.py` modified +29/-23 (52 lines); hunks: -83,46 +83,51 @@ def _eplb_place_experts_kernel(; -526,6 +531,7 @@ def place_experts(; symbols: _eplb_place_experts_kernel, place_experts
- `tests/models/test_deepseek_v4_aiter_mega_moe.py` modified +11/-4 (15 lines); hunks: -39,6 +39,7 @@ def _make_experts(; -53,7 +54,7 @@ def _make_experts(; symbols: _make_experts, _eplb_reference, test_eplb_place_experts_matches_reference

```diff
diff -- vllm/models/deepseek_v4/amd/mega_moe.py
@@ -83,46 +83,51 @@ def _eplb_place_experts_kernel(
+    TOPK_P2: tl.constexpr,
-    mask = rows < num_tokens
+    ks = tl.arange(0, TOPK_P2)
+    row_mask = rows < num_tokens
+    mask = row_mask[:, None] & (ks[None, :] < TOPK)
-    for k in tl.static_range(TOPK):
diff -- tests/models/test_deepseek_v4_aiter_mega_moe.py
@@ -39,6 +39,7 @@ def _make_experts(
+    top_k=2,
@@ -53,7 +54,7 @@ def _make_experts(
-        top_k=2,
+        top_k=top_k,
@@ -468,9 +469,14 @@ def _eplb_reference(ids, l2p, replica_count, num_unpadded, record, num_physical)
+# top_k 3 and 6 pad the [BLOCK_M, TOPK_P2] tile like the DSpark draft and target
```

### PR #75924 - [CI][Test] Add missing activation clamp field to DeepSeek V4.1 Marlin test config

- Link: https://github.com/vllm-project/vllm/pull/75924
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/deepseek_v41/nvidia/test_quantization.py`; associated commits `3eabfc615d5c`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +1/-0, 8 patch lines available.

- `tests/models/deepseek_v41/nvidia/test_quantization.py` modified +1/-0 (1 lines); hunks: -333,6 +333,7 @@ def mxfp4_experts(n, k):; symbols: mxfp4_experts

```diff
diff -- tests/models/deepseek_v41/nvidia/test_quantization.py
@@ -333,6 +333,7 @@ def mxfp4_experts(n, k):
+        activation_clamped_relu2_limit=None,
```

### PR #74939 - [Bugfix][Fast Start] Fix DeepSeek-V4.1 pre-processed weight loading compatibility

- Link: https://github.com/vllm-project/vllm/pull/74939
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/common/engram.py`, `vllm/models/deepseek_v41/nvidia/dspark.py`, `vllm/models/deepseek_v41/nvidia/model.py`, `vllm/models/deepseek_v41/nvidia/ops/fused_markov.py`, `vllm/models/deepseek_v41/nvidia/specialized_decode/__init__.py`; associated commits `5c87bb10d76c`
- Generated inventory (not a manual audit): GitHub files API, 12 files, +220/-64, 542 patch lines available.

- `vllm/models/deepseek_v41/common/engram.py` modified +39/-9 (48 lines); hunks: -26,7 +26,7; -53,7 +53,11; symbols: can_share_engram_tables, __init__, process_weights_after_loading, init_peer_exchange
- `vllm/models/deepseek_v41/nvidia/model.py` modified +29/-13 (42 lines); hunks: -68,6 +68,7; -971,6 +972,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, process_weights_after_loading
- `vllm/models/deepseek_v41/nvidia/ops/fused_markov.py` modified +6/-2 (8 lines); hunks: -6,6 +6,7; -149,8 +150,11 @@ def __init__(; symbols: __init__, __call__
- `vllm/models/deepseek_v41/nvidia/dspark.py` modified +2/-0 (2 lines); hunks: -45,6 +45,7; -134,6 +135,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- `vllm/models/deepseek_v41/nvidia/specialized_decode/__init__.py` modified +1/-1 (2 lines); hunks: -153,7 +153,7 @@ def specialized_decode_config(vllm_config: VllmConfig) -> De...; symbols: specialized_decode_config

```diff
diff -- vllm/models/deepseek_v41/common/engram.py
@@ -26,7 +26,7 @@
-from typing import BinaryIO
+from typing import Any, BinaryIO
@@ -53,7 +53,11 @@
-from vllm.model_executor.utils import set_weight_attrs
+from vllm.model_executor.utils import (
+    get_runtime_scratch_device,
diff -- vllm/models/deepseek_v41/nvidia/model.py
@@ -68,6 +68,7 @@
+from vllm.model_executor.utils import get_runtime_scratch_device
@@ -971,6 +972,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+            device=get_runtime_scratch_device(),
@@ -984,6 +986,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+                device=get_runtime_scratch_device(),
@@ -1019,7 +1022,12 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
diff -- vllm/models/deepseek_v41/nvidia/ops/fused_markov.py
@@ -6,6 +6,7 @@
```

### PR #73759 - [ROCm][Perf][DSv4.1] Mono: index projections in K1, TP-sharded Markov sampling, TP8 tag-free seam

- Link: https://github.com/vllm-project/vllm/pull/73759
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_dsv41_mono_decode.py`, `tests/models/test_dsv41_mono_k1_extras.py`, `tests/models/test_dsv41_mono_layers.py`, `tests/models/test_dsv41_mono_numerics.py`, `vllm/models/deepseek_v41/amd/dspark.py` and 17 files; associated commits `0929127c10ea`
- Generated inventory (not a manual audit): GitHub files API, 18 files, +2116/-48, 2604 patch lines available.

- `vllm/models/deepseek_v41/amd/mono/draft_head_sampled.py` added +641/-0 (641 lines); hunks: -0,0 +1,641; symbols: _poll_pause, _key32, _tile_logits, _peer_ptrs
- `tests/models/test_dsv41_mono_k1_extras.py` added +542/-0 (542 lines); hunks: -0,0 +1,542; symbols: _on_cdna4, _merge_widths, _paged_cache, _rope
- `tests/models/test_dsv41_mono_numerics.py` modified +204/-0 (204 lines); hunks: -1651,3 +1651,207 @@ def test_largestep_hook_matches_moe(; symbols: test_largestep_hook_matches_moe, _markov_inputs, _fused_markov_reference, _check_sampled_markov
- `vllm/models/deepseek_v41/amd/mono/stages/ixp.py` added +188/-0 (188 lines); hunks: -0,0 +1,188; symbols: ixp_tasks, mailbox_pairs, _ptrs, _poll_bounded
- `tests/models/test_dsv41_mono_decode.py` modified +168/-0 (168 lines); hunks: -1534,6 +1534,7 @@ def test_dspark_draft_model_samples_with_fused_markov(; -1544,6 +1545,9 @@ def test_dspark_draft_model_samples_with_fused_markov(; symbols: test_dspark_draft_model_samples_with_fused_markov, __getitem__, _sampled_spec, test_sampled_markov_head_gate
- `vllm/models/deepseek_v41/amd/mono/layer.py` modified +89/-12 (101 lines); hunks: -45,9 +45,11; -67,14 +69,22; symbols: MonoBuild, __post_init__, tuned, tp4_tuned
- `vllm/models/deepseek_v41/amd/mono/runner.py` modified +96/-3 (99 lines); hunks: -42,6 +42,8; -341,6 +343,19 @@ def __init__(; symbols: __init__, index_qx, _ixp_block, err_word
- `vllm/models/deepseek_v41/amd/mono_decode.py` modified +57/-4 (61 lines); hunks: -449,10 +449,49 @@ def _select(; -952,9 +991,23 @@ def __call__(; symbols: _select, _ixp_weights, MonoDecodeLayer, __call__

```diff
diff -- vllm/models/deepseek_v41/amd/mono/draft_head_sampled.py
@@ -0,0 +1,641 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""The DSpark draft's probabilistic Markov chain, vocab-sharded across TP ranks,
+in one launch (gfx950, --monokernel, TP8).
+`ops/fused_markov.py` serves `draft_sample_method=probabilistic` from the
+full-vocabulary base logits, so every rank first all-gathers them and then reads
diff -- tests/models/test_dsv41_mono_k1_extras.py
@@ -0,0 +1,542 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""DeepSeek-V4.1 mono layers on CDNA4 with random weights, against the paths
+they must match bit for bit:
+- K1's index projections (`stages.ixp`): an index source's layer run with
+  `ixp` (K1 computes the compressor's kv_score and the indexer's weights_proj)
diff -- tests/models/test_dsv41_mono_numerics.py
@@ -1651,3 +1651,207 @@ def test_largestep_hook_matches_moe(
```

### PR #67368 - [ROCm][Perf][DSv4.1] Compute the indexer head weights inside the MXFP4 Q quant launch

- Link: https://github.com/vllm-project/vllm/pull/67368
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_dsv41_mono_decode.py`, `vllm/models/deepseek_v41/amd/index_select.py`, `vllm/models/deepseek_v41/amd/rocm.py`, `vllm/models/deepseek_v41/attention.py`, `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/indexer.py`; associated commits `6c283453a55a`
- Generated inventory (not a manual audit): GitHub files API, 8 files, +584/-50, 921 patch lines available.

- `tests/models/test_dsv41_mono_decode.py` modified +119/-11 (130 lines); hunks: -9,7 +9,7; -228,8 +228,11 @@ def insert_cache(self, *args):; symbols: insert_cache, __call__, _index_layer, test_index_source_runs_its_chains_in_order_without_side_streams
- `vllm/models/deepseek_v41/amd/rocm.py` modified +40/-8 (48 lines); hunks: -20,6 +20,7; -79,6 +80,7; symbols: _produce_k, projects_weights, forward_q, akr_compressor_chain
- `vllm/models/deepseek_v41/attention.py` modified +8/-1 (9 lines); hunks: -1645,19 +1645,26 @@ def _produce_k(; symbols: _produce_k, projects_weights, forward_q
- `vllm/models/deepseek_v41/amd/index_select.py` modified +2/-5 (7 lines); hunks: -89,11 +89,8 @@ def keys() -> None:; symbols: keys, queries
- `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/indexer.py` modified +5/-1 (6 lines); hunks: -716,12 +716,16 @@ def forward_q(; symbols: forward_q
- `vllm/v1/attention/ops/rocm_paged_mxfp4_indexer.py` modified +40/-9 (49 lines); hunks: -41,6 +41,10; -174,30 +178,57 @@ def rocm_mxfp4_indexer_k_store(; symbols: rocm_mxfp4_indexer_k_store, rocm_mxfp4_indexer_q_projects_weights, rocm_mxfp4_indexer_q_quant

```diff
diff -- tests/models/test_dsv41_mono_decode.py
@@ -9,7 +9,7 @@
-from types import ModuleType, SimpleNamespace
+from types import MethodType, ModuleType, SimpleNamespace
@@ -228,8 +228,11 @@ def insert_cache(self, *args):
-        weights_proj=lambda normed: ("weights", None),
-        forward_q=lambda qr, qr_scale, weights, positions, rope: ("q", None, weights),
+        forward_q=lambda qr, qr_scale, weights, positions, rope, normed: (
diff -- vllm/models/deepseek_v41/amd/rocm.py
@@ -20,6 +20,7 @@
+from vllm.lora.layers.base import BaseLayerWithLoRA
@@ -79,6 +80,7 @@
+    rocm_mxfp4_indexer_q_projects_weights,
@@ -646,14 +648,26 @@ def _produce_k(
+    def projects_weights(self, hidden_states: torch.Tensor) -> bool:
+        return not isinstance(
diff -- vllm/models/deepseek_v41/attention.py
@@ -1645,19 +1645,26 @@ def _produce_k(
```

### PR #75813 - [Perf][Kernel][DSv4.1] Run the CuTe DSL mHC boundary on SM90 and clean Ampere obsolete kernels

- Link: https://github.com/vllm-project/vllm/pull/75813
- Status/date: merged / 2026-12-22
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/deepseek_v41/nvidia/specialized_decode/ampere/reference.py`, `tests/models/deepseek_v41/nvidia/test_mhc_dispatch.py`, `tests/models/deepseek_v41/nvidia/test_quantization.py`, `tests/models/test_deepseek_v41_pipeline.py`, `vllm/models/deepseek_v41/nvidia/dspark.py` and 15 files; associated commits `c1db7d824325`
- Generated inventory (not a manual audit): GitHub files API, 30 files, +479/-6287, 7535 patch lines available.

- `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/mhc.py` removed +0/-1760 (1760 lines); hunks: -1,1760 +0,0; symbols: _asm, load_words, load_weights4, load_weights2
- `vllm/models/deepseek_v41/nvidia/ops/mhc.py` modified +27/-423 (450 lines); hunks: -13,7 +13,6; -32,7 +31,6; symbols: supports_mhc_overlap, ampere_mhc_max_tokens, use_ampere_mhc, supports_ampere_mhc_overlap
- `tests/models/deepseek_v41/nvidia/specialized_decode/ampere/test_all_gather.py` removed +0/-443 (443 lines); hunks: -1,443 +0,0; symbols: _late, _rows, _buffer, _assert_gathered
- `vllm/models/deepseek_v41/nvidia/ops/mhc_boundary.py` modified +234/-78 (312 lines); hunks: -4,22 +4,28; -30,32 +36,102; symbols: BoundaryLayout, max_tokens, _co_resident_clusters, boundary_layout
- `tests/models/deepseek_v41/nvidia/specialized_decode/ampere/test_mhc.py` removed +0/-232 (232 lines); hunks: -1,232 +0,0; symbols: _inputs, randn, rand, _projection_terms
- `tests/models/deepseek_v41/nvidia/test_mhc_dispatch.py` modified +2/-215 (217 lines); hunks: -1,64 +1,13; -98,165 +47,3 @@ def test_supports_mhc_all_reduce(monkeypatch, value, tp, mul...; symbols: capability, set_capability, test_ampere_mhc_max_tokens, test_boundary_rows
- `tests/models/deepseek_v41/nvidia/specialized_decode/ampere/test_gemv.py` removed +0/-163 (163 lines); hunks: -1,163 +0,0; symbols: _weight, _bound, test_decode_bitwise, test_shapes
- `vllm/models/deepseek_v41/nvidia/quantization.py` modified +2/-146 (148 lines); hunks: -9,8 +9,7; -23,27 +22,15; symbols: mxfp8_linear_method_cls, _identity_index, DeferringMarlinExperts, process_weights_after_loading

```diff
diff -- vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/mhc.py
@@ -1,1760 +0,0 @@
-# SPDX-License-Identifier: Apache-2.0
-# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
-"""The mHC layer boundary of DeepSeek-V4.1 on SM80, in CuTe DSL.
-DeepSeek-V4.1 carries `hc = 4` residual streams per token (manifold
-hyper-connections, mHC). Every sublayer boundary does two things with them:
-1. **Post and collapse** (`reference.mhc_post_collapse`). The sublayer
diff -- vllm/models/deepseek_v41/nvidia/ops/mhc.py
@@ -13,7 +13,6 @@
-    mhc_pre_delayed_tilelang,
@@ -32,7 +31,6 @@
-    from ..specialized_decode.ampere.all_reduce import AmpereAllReduce
@@ -43,9 +41,6 @@
-# The SM80 boundaries' two-shot Lamport all-reduce, built once by
-# init_ampere_all_reduce.
diff -- tests/models/deepseek_v41/nvidia/specialized_decode/ampere/test_all_gather.py
@@ -1,443 +0,0 @@
```

### PR #75197 - [ROCm][Perf][DSv4.1] Fuse EPLB routes into the amd-kernels router

- Link: https://github.com/vllm-project/vllm/pull/75197
- Status/date: merged / 2026-12-22
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/deepseek_v41/amd/test_amd_kernels_routes.py`, `tests/models/test_deepseek_v4_aiter_mega_moe.py`, `vllm/models/deepseek_v4/amd/mega_moe.py`, `vllm/models/deepseek_v4/amd/model.py`, `vllm/models/deepseek_v41/amd/akr_moe.py`; associated commits `a9696c0afa4b`
- Generated inventory (not a manual audit): GitHub files API, 5 files, +140/-11, 260 patch lines available.

- `tests/models/deepseek_v41/amd/test_amd_kernels_routes.py` modified +59/-1 (60 lines); hunks: -397,6 +397,22 @@ def test_lm_head_matches_logits_processor(vllm_config):; -420,6 +436,7 @@ def moe(vllm_config):; symbols: test_lm_head_matches_logits_processor, _eplb_experts, moe, test_router_matches_stock
- `tests/models/test_deepseek_v4_aiter_mega_moe.py` modified +35/-3 (38 lines); hunks: -495,12 +495,28 @@ def test_eplb_place_experts_matches_reference(; -527,6 +543,21 @@ def test_eplb_place_experts_matches_reference(; symbols: test_eplb_place_experts_matches_reference, test_router_eplb_args_none_when_counting_experts, forward, experts
- `vllm/models/deepseek_v4/amd/mega_moe.py` modified +25/-1 (26 lines); hunks: -578,20 +578,44 @@ def append_shared_expert(; symbols: append_shared_expert, router_eplb_args, forward
- `vllm/models/deepseek_v41/amd/akr_moe.py` modified +13/-3 (16 lines); hunks: -62,8 +62,9 @@ def shared_takes_codes(m: int) -> bool:; -78,11 +79,20 @@ def router_topk(moe, x: torch.Tensor) -> tuple[torch.Tensor,...; symbols: shared_takes_codes, router_topk, SharedExpert
- `vllm/models/deepseek_v4/amd/model.py` modified +8/-3 (11 lines); hunks: -982,11 +982,14 @@ def _forward_mega_moe_routed(; -1004,8 +1007,10 @@ def _forward_mega_moe_routed(; symbols: _forward_mega_moe_routed

```diff
diff -- tests/models/deepseek_v41/amd/test_amd_kernels_routes.py
@@ -397,6 +397,22 @@ def test_lm_head_matches_logits_processor(vllm_config):
+def _eplb_experts(vllm_config):
+    """MegaMoE experts of a 384-expert layer with 8 redundant slots, for the
+    EPLB tables the router reads (their weights are never used)."""
+    from vllm.models.deepseek_v4.amd.mega_moe import DeepseekV4AiterMegaMoEExperts
+    return DeepseekV4AiterMegaMoEExperts(
+        vllm_config,
diff -- tests/models/test_deepseek_v4_aiter_mega_moe.py
@@ -495,12 +495,28 @@ def test_eplb_place_experts_matches_reference(
+    assert experts.router_eplb_args() is None
-    experts.eplb_state.should_record_tensor = torch.tensor(record, device="cuda")
-    experts.eplb_state.num_unpadded_tokens_tensors = [
+    state = experts.eplb_state
+    state.should_record_tensor = torch.tensor(record, device="cuda")
+    state.num_unpadded_tokens_tensors = [
diff -- vllm/models/deepseek_v4/amd/mega_moe.py
@@ -578,20 +578,44 @@ def append_shared_expert(
```

### PR #76311 - [Perf][DSv4.1][PCP] Size compressor tail gathers by active segments

- Link: https://github.com/vllm-project/vllm/pull/76311
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v41/compressor.py`, `vllm/models/deepseek_v41/nvidia/model_state.py`; associated commits `de775e05a79b`
- Generated inventory (not a manual audit): GitHub files API, 4 files, +73/-15, 237 patch lines available.

- `vllm/models/deepseek_v41/nvidia/model_state.py` modified +30/-7 (37 lines); hunks: -12,6 +12,7; -153,17 +154,29 @@ def _gather_replay_batch_kernel(; symbols: _gather_replay_batch_kernel, ReplayAttnMetadata, DeepseekV41AttnMetadata, __init__
- `vllm/models/deepseek_v41/compressor.py` modified +17/-3 (20 lines); hunks: -136,6 +136,8 @@ def build(; -163,20 +165,32 @@ def build(; symbols: build, _link_pcp_chunks

```diff
diff -- vllm/models/deepseek_v41/nvidia/model_state.py
@@ -12,6 +12,7 @@
+from vllm.models.deepseek_v41.compressor import CompressorMetadataBuilder
@@ -153,17 +154,29 @@ def _gather_replay_batch_kernel(
-class ReplayAttnMetadata(ModelSpecificAttnMetadata):
-    """Hands the batch's replay starts to the sliding-window builders."""
+class DeepseekV41AttnMetadata(ModelSpecificAttnMetadata):
+    """Pass replay starts and the eager PCP segment limit to their builders."""
diff -- vllm/models/deepseek_v41/compressor.py
@@ -136,6 +136,8 @@ def build(
+        *,
+        pcp_max_num_segments: int | None = None,
@@ -163,20 +165,32 @@ def build(
-            self._link_pcp_chunks(metadata, common_attn_metadata.num_reqs, positions)
+            self._link_pcp_chunks(
+                metadata,
```

### PR #77451 - [Bugfix][Frontend] Emit assistant header for leading system messages in DeepSeek-V4.1

- Link: https://github.com/vllm-project/vllm/pull/77451
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `tests/tokenizers_/test_deepseek_v41.py`, `vllm/tokenizers/deepseek_v41_encoding.py`; associated commits `8e641252c7fd`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +64/-4, 85 patch lines available.

- `tests/tokenizers_/test_deepseek_v41.py` modified +56/-0 (56 lines); hunks: -228,6 +228,62 @@ def test_mid_system_gets_its_own_marker_and_generation_head...; symbols: test_mid_system_gets_its_own_marker_and_generation_header, test_system_only_request_generation_header, test_leading_system_before_assistant_gets_assistant_header, renderer
- `vllm/tokenizers/deepseek_v41_encoding.py` modified +8/-4 (12 lines); hunks: -517,13 +517,17 @@ def render_message(; symbols: render_message

```diff
diff -- tests/tokenizers_/test_deepseek_v41.py
@@ -228,6 +228,62 @@ def test_mid_system_gets_its_own_marker_and_generation_header():
+@pytest.mark.parametrize(
+    ("kwargs", "expected"),
+    [
+        (
+            {"thinking": False},
+            (
diff -- vllm/tokenizers/deepseek_v41_encoding.py
@@ -517,13 +517,17 @@ def render_message(
-        messages[index].get("role") in ["user", "developer"]
-        or (messages[index].get("role") == "system" and index > 0)
+        role in ["user", "developer"]
+        or (
+            role == "system"
+            and (index > 0 or is_last or messages[index + 1].get("role") == "assistant")
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
