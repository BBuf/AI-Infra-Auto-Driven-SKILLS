# vLLM Inkling Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `benchmarks/kernels/benchmark_inkling_qkvr_prep.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841) |
| `recipes/models/thinkingmachines/Inkling-2-Mini.yaml` | [#69027](https://github.com/vllm-project/vllm/pull/69027), [#69039](https://github.com/vllm-project/vllm/pull/69039), [#69165](https://github.com/vllm-project/vllm/pull/69165), [#69296](https://github.com/vllm-project/vllm/pull/69296), [#70581](https://github.com/vllm-project/vllm/pull/70581) |
| `recipes/models/thinkingmachines/Inkling-2-Small-MXFP8.yaml` | [#67685](https://github.com/vllm-project/vllm/pull/67685), [#68864](https://github.com/vllm-project/vllm/pull/68864) |
| `recipes/models/thinkingmachines/Inkling-2-Small.yaml` | [#67319](https://github.com/vllm-project/vllm/pull/67319), [#67322](https://github.com/vllm-project/vllm/pull/67322), [#68864](https://github.com/vllm-project/vllm/pull/68864), [#70342](https://github.com/vllm-project/vllm/pull/70342) |
| `recipes/models/thinkingmachines/Inkling-Small.yaml` | no retained PR matched this path |
| `recipes/models/thinkingmachines/Inkling.yaml` | no retained PR matched this path |
| `rust/src/chat/src/multimodal/models/inkling2.rs` | [#67325](https://github.com/vllm-project/vllm/pull/67325), [#69028](https://github.com/vllm-project/vllm/pull/69028) |
| `rust/src/chat/src/multimodal/models/inkling2/tests.rs` | [#67325](https://github.com/vllm-project/vllm/pull/67325) |
| `rust/src/chat/src/renderer/inkling/fixtures/text_audio_input.json` | [#48799](https://github.com/vllm-project/vllm/pull/48799) |
| `rust/src/chat/src/renderer/inkling/fixtures/text_audio_output.txt` | [#48799](https://github.com/vllm-project/vllm/pull/48799), [#73038](https://github.com/vllm-project/vllm/pull/73038) |
| `rust/src/chat/src/renderer/inkling/fixtures/text_image_input.json` | [#48799](https://github.com/vllm-project/vllm/pull/48799) |
| `rust/src/chat/src/renderer/inkling/fixtures/text_image_output.txt` | [#48799](https://github.com/vllm-project/vllm/pull/48799), [#73038](https://github.com/vllm-project/vllm/pull/73038) |
| `rust/src/chat/src/renderer/inkling/fixtures/tool_declare_input.json` | [#48799](https://github.com/vllm-project/vllm/pull/48799) |
| `rust/src/chat/src/renderer/inkling/fixtures/tool_declare_output.txt` | [#48799](https://github.com/vllm-project/vllm/pull/48799) |
| `rust/src/chat/src/renderer/inkling/fixtures/tool_media_input.json` | [#67398](https://github.com/vllm-project/vllm/pull/67398) |
| `rust/src/chat/src/renderer/inkling/fixtures/tool_media_output.txt` | [#67398](https://github.com/vllm-project/vllm/pull/67398), [#73038](https://github.com/vllm-project/vllm/pull/73038) |
| `rust/src/chat/src/renderer/inkling/fixtures/tool_round_trip_input.json` | [#48799](https://github.com/vllm-project/vllm/pull/48799) |
| `rust/src/chat/src/renderer/inkling/fixtures/tool_round_trip_output.txt` | [#48799](https://github.com/vllm-project/vllm/pull/48799) |
| `rust/src/chat/src/renderer/inkling/inkling2.rs` | [#67325](https://github.com/vllm-project/vllm/pull/67325) |
| `rust/src/chat/src/renderer/inkling/inkling2/tests.rs` | [#67325](https://github.com/vllm-project/vllm/pull/67325) |
| `rust/src/chat/src/renderer/inkling/mod.rs` | [#48799](https://github.com/vllm-project/vllm/pull/48799), [#67325](https://github.com/vllm-project/vllm/pull/67325), [#67398](https://github.com/vllm-project/vllm/pull/67398), [#73038](https://github.com/vllm-project/vllm/pull/73038) |
| `rust/src/chat/src/renderer/inkling/tests.rs` | [#48799](https://github.com/vllm-project/vllm/pull/48799), [#67325](https://github.com/vllm-project/vllm/pull/67325), [#67398](https://github.com/vllm-project/vllm/pull/67398), [#73038](https://github.com/vllm-project/vllm/pull/73038) |
| `rust/src/parser/src/unified/inkling.rs` | [#48799](https://github.com/vllm-project/vllm/pull/48799), [#50403](https://github.com/vllm-project/vllm/pull/50403), [#67325](https://github.com/vllm-project/vllm/pull/67325) |
| `tests/models/inkling/rocm/conftest.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841) |
| `tests/models/inkling/rocm/test_model_alignment.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841) |
| `tests/models/inkling/rocm/test_mxfp4_load.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841) |
| `tests/models/inkling/rocm/test_rel_attention.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841) |
| `tests/models/inkling/rocm/test_rocm_mtp_input_fusion.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841) |
| `tests/models/inkling/rocm/test_sconv_cache_layout.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841) |
| `tests/models/inkling/test_contract_validation.py` | [#48799](https://github.com/vllm-project/vllm/pull/48799), [#48822](https://github.com/vllm-project/vllm/pull/48822), [#48869](https://github.com/vllm-project/vllm/pull/48869), [#49485](https://github.com/vllm-project/vllm/pull/49485), [#68975](https://github.com/vllm-project/vllm/pull/68975) |
| `tests/models/inkling/test_fa4_rel_attention.py` | [#48799](https://github.com/vllm-project/vllm/pull/48799), [#48858](https://github.com/vllm-project/vllm/pull/48858), [#49315](https://github.com/vllm-project/vllm/pull/49315), [#69960](https://github.com/vllm-project/vllm/pull/69960) |
| `tests/models/inkling/test_fa4_warmup.py` | [#48799](https://github.com/vllm-project/vllm/pull/48799), [#49315](https://github.com/vllm-project/vllm/pull/49315), [#68975](https://github.com/vllm-project/vllm/pull/68975) |
| `tests/models/inkling/test_mm_towers.py` | [#48799](https://github.com/vllm-project/vllm/pull/48799) |
| `tests/models/inkling/test_moe_weight_layout.py` | [#48799](https://github.com/vllm-project/vllm/pull/48799), [#48876](https://github.com/vllm-project/vllm/pull/48876), [#48884](https://github.com/vllm-project/vllm/pull/48884), [#48990](https://github.com/vllm-project/vllm/pull/48990), [#49258](https://github.com/vllm-project/vllm/pull/49258) |
| `tests/models/inkling/test_mtp_input_fusion.py` | [#48869](https://github.com/vllm-project/vllm/pull/48869) |
| `tests/models/inkling/test_qkvr_prep.py` | [#48799](https://github.com/vllm-project/vllm/pull/48799), [#51951](https://github.com/vllm-project/vllm/pull/51951), [#69444](https://github.com/vllm-project/vllm/pull/69444) |
| `tests/models/inkling/test_sconv_metadata.py` | [#48799](https://github.com/vllm-project/vllm/pull/48799) |
| `tests/models/inkling2/test_allreduce.py` | [#67325](https://github.com/vllm-project/vllm/pull/67325), [#67685](https://github.com/vllm-project/vllm/pull/67685), [#69028](https://github.com/vllm-project/vllm/pull/69028), [#69444](https://github.com/vllm-project/vllm/pull/69444), [#71266](https://github.com/vllm-project/vllm/pull/71266) |
| `tests/models/inkling2/test_attention.py` | [#67325](https://github.com/vllm-project/vllm/pull/67325), [#67685](https://github.com/vllm-project/vllm/pull/67685), [#67880](https://github.com/vllm-project/vllm/pull/67880), [#69028](https://github.com/vllm-project/vllm/pull/69028), [#70581](https://github.com/vllm-project/vllm/pull/70581), [#70848](https://github.com/vllm-project/vllm/pull/70848) |
| `tests/models/inkling2/test_core_ops.py` | [#67325](https://github.com/vllm-project/vllm/pull/67325), [#67685](https://github.com/vllm-project/vllm/pull/67685), [#69028](https://github.com/vllm-project/vllm/pull/69028), [#69168](https://github.com/vllm-project/vllm/pull/69168), [#69444](https://github.com/vllm-project/vllm/pull/69444), [#70246](https://github.com/vllm-project/vllm/pull/70246), [#70581](https://github.com/vllm-project/vllm/pull/70581), [#70848](https://github.com/vllm-project/vllm/pull/70848), [#75723](https://github.com/vllm-project/vllm/pull/75723) |
| `tests/models/inkling2/test_dspark.py` | [#67325](https://github.com/vllm-project/vllm/pull/67325), [#67685](https://github.com/vllm-project/vllm/pull/67685), [#67880](https://github.com/vllm-project/vllm/pull/67880), [#69028](https://github.com/vllm-project/vllm/pull/69028), [#70848](https://github.com/vllm-project/vllm/pull/70848) |
| `tests/models/inkling2/test_mega_moe.py` | [#69767](https://github.com/vllm-project/vllm/pull/69767) |
| `tests/models/inkling2/test_model.py` | [#67325](https://github.com/vllm-project/vllm/pull/67325), [#67685](https://github.com/vllm-project/vllm/pull/67685), [#67880](https://github.com/vllm-project/vllm/pull/67880), [#69028](https://github.com/vllm-project/vllm/pull/69028), [#69444](https://github.com/vllm-project/vllm/pull/69444), [#70799](https://github.com/vllm-project/vllm/pull/70799), [#70848](https://github.com/vllm-project/vllm/pull/70848), [#71190](https://github.com/vllm-project/vllm/pull/71190) |
| `tests/models/inkling2/test_moe.py` | [#67325](https://github.com/vllm-project/vllm/pull/67325), [#67685](https://github.com/vllm-project/vllm/pull/67685), [#67880](https://github.com/vllm-project/vllm/pull/67880), [#68761](https://github.com/vllm-project/vllm/pull/68761), [#69028](https://github.com/vllm-project/vllm/pull/69028), [#70465](https://github.com/vllm-project/vllm/pull/70465), [#70848](https://github.com/vllm-project/vllm/pull/70848), [#71803](https://github.com/vllm-project/vllm/pull/71803), [#73186](https://github.com/vllm-project/vllm/pull/73186), [#74131](https://github.com/vllm-project/vllm/pull/74131) |
| `tests/models/inkling2/test_processing.py` | [#67325](https://github.com/vllm-project/vllm/pull/67325) |
| `tests/models/inkling2/test_vision.py` | [#67325](https://github.com/vllm-project/vllm/pull/67325), [#67685](https://github.com/vllm-project/vllm/pull/67685), [#67880](https://github.com/vllm-project/vllm/pull/67880), [#69028](https://github.com/vllm-project/vllm/pull/69028), [#70848](https://github.com/vllm-project/vllm/pull/70848) |
| `tests/parser/engine/test_inkling.py` | [#48799](https://github.com/vllm-project/vllm/pull/48799), [#49876](https://github.com/vllm-project/vllm/pull/49876), [#50403](https://github.com/vllm-project/vllm/pull/50403), [#50528](https://github.com/vllm-project/vllm/pull/50528), [#51391](https://github.com/vllm-project/vllm/pull/51391), [#58792](https://github.com/vllm-project/vllm/pull/58792), [#67325](https://github.com/vllm-project/vllm/pull/67325), [#69297](https://github.com/vllm-project/vllm/pull/69297) |
| `tests/renderers/test_inkling.py` | [#48799](https://github.com/vllm-project/vllm/pull/48799), [#66891](https://github.com/vllm-project/vllm/pull/66891), [#67325](https://github.com/vllm-project/vllm/pull/67325), [#70511](https://github.com/vllm-project/vllm/pull/70511) |
| `vllm/models/inkling/__init__.py` | [#48799](https://github.com/vllm-project/vllm/pull/48799), [#48841](https://github.com/vllm-project/vllm/pull/48841), [#48869](https://github.com/vllm-project/vllm/pull/48869) |
| `vllm/models/inkling/amd/__init__.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841) |
| `vllm/models/inkling/amd/attention.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841), [#68975](https://github.com/vllm-project/vllm/pull/68975) |
| `vllm/models/inkling/amd/layernorm.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841) |
| `vllm/models/inkling/amd/logits_processor.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841) |
| `vllm/models/inkling/amd/mlp.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841) |
| `vllm/models/inkling/amd/model.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841), [#68975](https://github.com/vllm-project/vllm/pull/68975) |
| `vllm/models/inkling/amd/moe.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841), [#68975](https://github.com/vllm-project/vllm/pull/68975) |
| `vllm/models/inkling/amd/mtp.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841), [#50806](https://github.com/vllm-project/vllm/pull/50806), [#61921](https://github.com/vllm-project/vllm/pull/61921), [#68975](https://github.com/vllm-project/vllm/pull/68975) |
| `vllm/models/inkling/amd/ops/__init__.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841) |
| `vllm/models/inkling/amd/ops/fa4_rel_attention.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841) |
| `vllm/models/inkling/amd/ops/fa4_warmup.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841) |
| `vllm/models/inkling/amd/ops/gluon/__init__.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841) |
| `vllm/models/inkling/amd/ops/gluon/rel_mha_decode_gfx950.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841) |
| `vllm/models/inkling/amd/ops/gluon/rel_mha_extend_gfx950.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841) |
| `vllm/models/inkling/amd/ops/gluon/utils.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841) |
| `vllm/models/inkling/amd/ops/norm.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841) |
| `vllm/models/inkling/amd/ops/qkvr_prep.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841) |
| `vllm/models/inkling/amd/ops/rel_attention_decode.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841) |
| `vllm/models/inkling/amd/ops/sconv.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841) |
| `vllm/models/inkling/amd/ops/silu_and_mul.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841) |
| `vllm/models/inkling/amd/sconv_swa_attn.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841), [#70473](https://github.com/vllm-project/vllm/pull/70473) |
| `vllm/models/inkling/amd/short_conv.py` | [#48841](https://github.com/vllm-project/vllm/pull/48841) |
| `vllm/models/inkling/common/__init__.py` | [#48799](https://github.com/vllm-project/vllm/pull/48799) |
| `vllm/models/inkling/common/mm_preprocess.py` | [#48799](https://github.com/vllm-project/vllm/pull/48799), [#61883](https://github.com/vllm-project/vllm/pull/61883), [#68975](https://github.com/vllm-project/vllm/pull/68975) |
| `vllm/models/inkling/common/towers.py` | [#48799](https://github.com/vllm-project/vllm/pull/48799), [#49485](https://github.com/vllm-project/vllm/pull/49485), [#68975](https://github.com/vllm-project/vllm/pull/68975) |
| `vllm/models/inkling/nvidia/__init__.py` | [#48799](https://github.com/vllm-project/vllm/pull/48799) |
| `vllm/models/inkling/nvidia/attention.py` | [#48799](https://github.com/vllm-project/vllm/pull/48799), [#48822](https://github.com/vllm-project/vllm/pull/48822), [#49315](https://github.com/vllm-project/vllm/pull/49315), [#51951](https://github.com/vllm-project/vllm/pull/51951), [#68975](https://github.com/vllm-project/vllm/pull/68975), [#69960](https://github.com/vllm-project/vllm/pull/69960) |
| `vllm/models/inkling/nvidia/layernorm.py` | [#48799](https://github.com/vllm-project/vllm/pull/48799) |
| `vllm/models/inkling/nvidia/logits_processor.py` | [#48799](https://github.com/vllm-project/vllm/pull/48799), [#48884](https://github.com/vllm-project/vllm/pull/48884) |
| `vllm/models/inkling/nvidia/mlp.py` | [#48799](https://github.com/vllm-project/vllm/pull/48799), [#49487](https://github.com/vllm-project/vllm/pull/49487) |
| `vllm/models/inkling/nvidia/model.py` | [#48799](https://github.com/vllm-project/vllm/pull/48799), [#48869](https://github.com/vllm-project/vllm/pull/48869), [#48884](https://github.com/vllm-project/vllm/pull/48884), [#48990](https://github.com/vllm-project/vllm/pull/48990), [#49258](https://github.com/vllm-project/vllm/pull/49258), [#50697](https://github.com/vllm-project/vllm/pull/50697), [#51951](https://github.com/vllm-project/vllm/pull/51951), [#68975](https://github.com/vllm-project/vllm/pull/68975) |
| ... | 81 more files omitted from table; all were used for git tracing. |

## PR Coverage Summary

- Git timeline checked through [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a) on 2026-12-26
- Git-traced PRs: 64
- Extra PRs preserved from existing docs: 1
- Total PRs in this document: 65
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-07-16 | [#48799](https://github.com/vllm-project/vllm/pull/48799) | merged | [Model] Add Inkling model support [1/N] | `vllm/models/inkling/nvidia/ops/qkvr_prep.py`, `vllm/models/inkling/nvidia/ops/lamport.py`, `vllm/models/inkling/nvidia/model.py` |
| 2026-07-16 | [#48822](https://github.com/vllm-project/vllm/pull/48822) | merged | [Model] Add PW CUDA graph support for Inkling [2/N] | `tests/models/inkling/test_contract_validation.py`, `vllm/models/inkling/nvidia/ops/sconv.py`, `vllm/models/inkling/nvidia/sconv_swa_attn.py` |
| 2026-07-16 | [#48858](https://github.com/vllm-project/vllm/pull/48858) | merged | [Model] Add Hopper FA4 relative attention for Inkling | `vllm/models/inkling/nvidia/ops/fa4_rel_attention.py`, `tests/models/inkling/test_fa4_rel_attention.py` |
| 2026-07-16 | [#48869](https://github.com/vllm-project/vllm/pull/48869) | merged | [Model] Add Inkling MTP=1 support [3/N] | `vllm/models/inkling/nvidia/mtp.py`, `tests/models/inkling/test_mtp_input_fusion.py`, `vllm/models/inkling/nvidia/ops/norm.py` |
| 2026-07-17 | [#48884](https://github.com/vllm-project/vllm/pull/48884) | merged | [Model] Add Inkling LoRA support [4/N] | `vllm/models/inkling/nvidia/moe.py`, `vllm/lora/layers/fused_moe.py`, `vllm/models/inkling/nvidia/logits_processor.py` |
| 2026-07-18 | [#48990](https://github.com/vllm-project/vllm/pull/48990) | merged | [Model] Use standard ModelOpt config for Inkling NVFP4 | `vllm/models/inkling/nvidia/moe.py`, `tests/models/inkling/test_moe_weight_layout.py`, `vllm/models/inkling/nvidia/model.py` |
| 2026-07-23 | [#49485](https://github.com/vllm-project/vllm/pull/49485) | merged | [Bugfix][Model] Remove SciPy dependency from Inkling scale planning | `tests/models/inkling/test_contract_validation.py`, `vllm/models/inkling/common/towers.py` |
| 2026-07-23 | [#49487](https://github.com/vllm-project/vllm/pull/49487) | merged | [Performance][Model] Avoid transient Inkling result allocations (performance, and OOM prevention on smaller memory configurations) | `vllm/models/inkling/nvidia/mlp.py`, `vllm/models/inkling/nvidia/moe.py` |
| 2026-07-24 | [#49258](https://github.com/vllm-project/vllm/pull/49258) | merged | [Model] Support llm-compressor Inkling NVFP4 weights | `tests/models/inkling/test_moe_weight_layout.py`, `vllm/models/inkling/nvidia/moe.py`, `vllm/models/inkling/nvidia/model.py` |
| 2026-07-27 | [#48841](https://github.com/vllm-project/vllm/pull/48841) | merged | [ROCm] [Model] Enable TML inkling | `vllm/models/inkling/amd/ops/gluon/rel_mha_decode_gfx950.py`, `vllm/models/inkling/amd/ops/qkvr_prep.py`, `vllm/models/inkling/amd/ops/gluon/rel_mha_extend_gfx950.py` |
| 2026-07-29 | [#48876](https://github.com/vllm-project/vllm/pull/48876) | merged | [Model] Add Inkling compressed-tensors dynamic FP8 support | `tests/models/inkling/test_moe_weight_layout.py`, `vllm/models/inkling/nvidia/moe.py` |
| 2026-07-30 | [#50403](https://github.com/vllm-project/vllm/pull/50403) | merged | [Frontend] Preserve bare Inkling text in Python and Rust parsers | `tests/parser/engine/test_inkling.py`, `vllm/parser/inkling.py` |
| 2026-08-04 | [#50697](https://github.com/vllm-project/vllm/pull/50697) | merged | [Kernel][Inkling] Fuse shared-expert partial addition into the Lamport collective | `vllm/models/inkling/nvidia/ops/lamport.py`, `vllm/models/inkling/nvidia/model.py`, `vllm/models/inkling/nvidia/moe.py` |
| 2026-08-05 | [#50806](https://github.com/vllm-project/vllm/pull/50806) | merged | [ROCm] Restore Inkling MTP backend parity | `vllm/models/inkling/amd/mtp.py` |
| 2026-08-08 | [#49876](https://github.com/vllm-project/vllm/pull/49876) | merged | [Bugfix][Parser] Confirm reasoning end when an Inkling content block opens | `tests/parser/engine/test_inkling.py`, `vllm/parser/inkling.py` |
| 2026-08-08 | [#51391](https://github.com/vllm-project/vllm/pull/51391) | merged | [Bugfix][Parser] Prevent Inkling block-end leakage with tools | `tests/parser/engine/test_inkling.py`, `vllm/parser/engine/streaming_parser_engine.py` |
| 2026-08-10 | [#50528](https://github.com/vllm-project/vllm/pull/50528) | merged | [Bugfix][Parser] Emit REASONING_END for Inkling tool calls that follow no thinking block | `tests/parser/engine/test_inkling.py`, `vllm/parser/inkling.py` |
| 2026-08-11 | [#49315](https://github.com/vllm-project/vllm/pull/49315) | merged | [2/N][Feat][Perf] Add new warmup infrastructure for JITs. Add predicate filtering for JIT warmup, and migrate Inkling FA4 | `vllm/models/inkling/nvidia/ops/fa4_rel_attention.py`, `tests/models/inkling/test_fa4_warmup.py`, `vllm/models/inkling/nvidia/attention.py` |
| 2026-08-11 | [#51850](https://github.com/vllm-project/vllm/pull/51850) | merged | [Bugfix] Support HF-config compat for Inkling | `vllm/models/inkling/configs.py` |
| 2026-09-26 | [#58792](https://github.com/vllm-project/vllm/pull/58792) | merged | [Bugfix][Frontend] Fix Inkling tool name leaking into content after reasoning | `tests/parser/engine/test_inkling.py`, `vllm/parser/inkling.py` |
| 2026-10-16 | [#61921](https://github.com/vllm-project/vllm/pull/61921) | merged | [Bugfix][Model] Honor quantization config in Inkling MTP | `vllm/models/inkling/amd/mtp.py`, `vllm/models/inkling/nvidia/mtp.py` |
| 2026-10-17 | [#61883](https://github.com/vllm-project/vllm/pull/61883) | merged | [Chore] Use upstream Transformers InklingProcessor | `vllm/models/inkling/common/mm_preprocess.py` |
| 2026-11-09 | [#51951](https://github.com/vllm-project/vllm/pull/51951) | merged | [Bugfix][Model] Fix Inkling NVIDIA sconv cache block-size mismatch | `tests/models/inkling/test_qkvr_prep.py`, `vllm/models/inkling/nvidia/sconv_swa_attn.py`, `vllm/models/inkling/nvidia/short_conv.py` |
| 2026-11-12 | [#66891](https://github.com/vllm-project/vllm/pull/66891) | merged | [Bugfix][Frontend] Render tool-result media in the Inkling renderer | `tests/renderers/test_inkling.py`, `vllm/renderers/inkling_encoding.py` |
| 2026-11-12 | [#67319](https://github.com/vllm-project/vllm/pull/67319) | merged | [Recipe] Add Inkling 2 Small | `recipes/models/thinkingmachines/Inkling-2-Small.yaml` |
| 2026-11-12 | [#67322](https://github.com/vllm-project/vllm/pull/67322) | merged | [Recipe] Use the inkling-2-small image for Inkling 2 Small | `recipes/models/thinkingmachines/Inkling-2-Small.yaml` |
| 2026-11-13 | [#67398](https://github.com/vllm-project/vllm/pull/67398) | merged | [Rust Frontend] Render tool-result media in the Inkling renderer | `rust/src/chat/src/renderer/inkling/fixtures/tool_media_input.json`, `rust/src/chat/src/renderer/inkling/mod.rs`, `rust/src/chat/src/renderer/inkling/tests.rs` |
| 2026-11-18 | [#67325](https://github.com/vllm-project/vllm/pull/67325) | merged | [Model] Add Inkling 2 Small | `vllm/models/inkling2/nvidia/ops/attention.py`, `vllm/models/inkling2/nvidia/ops/moe.py`, `vllm/models/inkling2/nvidia/ops/sconv.py` |
| 2026-11-19 | [#67880](https://github.com/vllm-project/vllm/pull/67880) | merged | [Model] Inkling 2: Hopper (SM90) support | `vllm/models/inkling2/nvidia/ops/attention_sm90.py`, `vllm/models/inkling2/nvidia/ops/moe_sm90.py`, `vllm/models/inkling2/nvidia/ops/attention.py` |
| 2026-11-19 | [#68761](https://github.com/vllm-project/vllm/pull/68761) | merged | [Model][Perf] Inkling 2: Humming expert GEMMs on Hopper | `vllm/models/inkling2/nvidia/ops/moe_sm90.py`, `tests/models/inkling2/test_moe.py`, `vllm/models/inkling2/nvidia/moe.py` |
| 2026-11-20 | [#68864](https://github.com/vllm-project/vllm/pull/68864) | merged | [Recipe] Inkling 2 Small: serve from nightly and add Hopper (H200) | `recipes/models/thinkingmachines/Inkling-2-Small-MXFP8.yaml`, `recipes/models/thinkingmachines/Inkling-2-Small.yaml` |
| 2026-11-20 | [#68975](https://github.com/vllm-project/vllm/pull/68975) | merged | [Model] Use upstream Transformers configs for Inkling | `vllm/models/inkling/amd/model.py`, `vllm/models/inkling/nvidia/model.py`, `tests/models/inkling/test_contract_validation.py` |
| 2026-11-20 | [#69027](https://github.com/vllm-project/vllm/pull/69027) | merged | [Recipe] Add Inkling 2 Mini | `recipes/models/thinkingmachines/Inkling-2-Mini.yaml` |
| 2026-11-20 | [#69039](https://github.com/vllm-project/vllm/pull/69039) | merged | [Recipe] Inkling 2 Mini: serve the full 1M context on one GPU | `recipes/models/thinkingmachines/Inkling-2-Mini.yaml` |
| 2026-11-21 | [#69028](https://github.com/vllm-project/vllm/pull/69028) | merged | [Model] Add Inkling 2 Mini | `vllm/models/inkling2/nvidia/loop.py`, `tests/models/inkling2/test_model.py`, `tests/models/inkling2/test_core_ops.py` |
| 2026-11-21 | [#69021](https://github.com/vllm-project/vllm/pull/69021) | merged | [Perf][Model] Inkling 2: keep the TMA k_group_partials path on SM12x | `vllm/models/inkling2/nvidia/ops/linear.py` |
| 2026-11-22 | [#69168](https://github.com/vllm-project/vllm/pull/69168) | merged | [Perf][Inkling2-Mini] Improve small M GEMM on 5090 (sm120) | `vllm/models/inkling2/nvidia/ops/ll_gemm_sm120.py`, `vllm/models/inkling2/nvidia/loop.py`, `vllm/models/inkling2/nvidia/attention.py` |
| 2026-11-23 | [#69296](https://github.com/vllm-project/vllm/pull/69296) | merged | [Recipe] Inkling 2 Mini: use the nightly image | `recipes/models/thinkingmachines/Inkling-2-Mini.yaml` |
| 2026-11-26 | [#69297](https://github.com/vllm-project/vllm/pull/69297) | merged | [Bugfix][Parser] Stream long Inkling tool arguments without re-parsing | `tests/parser/engine/test_inkling.py`, `vllm/parser/inkling.py` |
| 2026-11-27 | [#70246](https://github.com/vllm-project/vllm/pull/70246) | merged | [Bugfix][Inkling2] Read the conv cache in short_conv prefill tiles that end in padding | `tests/models/inkling2/test_core_ops.py`, `vllm/models/inkling2/nvidia/ops/sconv.py` |
| 2026-11-27 | [#69165](https://github.com/vllm-project/vllm/pull/69165) | merged | [Model][Hardware] Inkling 2: run on Ampere and Ada (SM80/SM86/SM89) | `vllm/models/inkling2/nvidia/ops/linear.py`, `vllm/models/inkling2/nvidia/ops/sconv.py`, `vllm/models/inkling2/nvidia/ops/attention.py` |
| 2026-11-27 | [#69960](https://github.com/vllm-project/vllm/pull/69960) | merged | [Model][Hardware] Inkling: relative attention on SM8x via Inkling 2's Triton kernel | `vllm/models/inkling/nvidia/ops/fa4_rel_attention.py`, `tests/models/inkling/test_fa4_rel_attention.py`, `vllm/models/inkling/nvidia/attention.py` |
| 2026-11-27 | [#69452](https://github.com/vllm-project/vllm/pull/69452) | merged | [Bugfix][Model] Inkling 2: stop Triton %16 recompiles in prefill attention | `vllm/models/inkling2/nvidia/ops/sconv.py`, `vllm/models/inkling2/nvidia/ops/attention_sm90.py` |
| 2026-11-27 | [#69666](https://github.com/vllm-project/vllm/pull/69666) | merged | [Bugfix] Use the public Gluon reinterpret API for Inkling 2 | `vllm/models/inkling2/nvidia/ops/attention.py` |
| 2026-11-28 | [#70185](https://github.com/vllm-project/vllm/pull/70185) | merged | [Bugfix][Model] Enable Inkling 2 expert GEMMs on Rubin (SM107) | `vllm/models/inkling2/nvidia/ops/trtllm_bmm.py` |
| 2026-11-29 | [#70511](https://github.com/vllm-project/vllm/pull/70511) | merged | [Bugfix][Frontend] Render image_pil parts in the Inkling chat renderers | `tests/renderers/test_inkling.py`, `vllm/renderers/inkling_encoding.py` |
| 2026-11-30 | [#70581](https://github.com/vllm-project/vllm/pull/70581) | merged | [Model][Hardware] Inkling 2: enable FP8 (E4M3) KV cache on Ampere and Ada (SM80/SM86/SM89) | `vllm/models/inkling2/nvidia/ops/attention_sm90.py`, `tests/models/inkling2/test_core_ops.py`, `vllm/models/inkling2/nvidia/ops/sconv.py` |
| 2026-11-30 | [#70342](https://github.com/vllm-project/vllm/pull/70342) | merged | [Model] Inkling2: support batch-sharded sampling | `vllm/models/inkling2/nvidia/model.py`, `recipes/models/thinkingmachines/Inkling-2-Small.yaml` |
| 2026-12-01 | [#70200](https://github.com/vllm-project/vllm/pull/70200) | merged | [Bugfix][Model] Inkling 2: observe every mbarrier phase in SM100 decode attention | `vllm/models/inkling2/nvidia/ops/attention.py` |
| 2026-12-03 | [#71266](https://github.com/vllm-project/vllm/pull/71266) | merged | [XPU][UT] Skip CUDA-only Inkling2 MNNVL allreduce tests on non-CUDA platforms | `tests/models/inkling2/test_allreduce.py` |
| 2026-12-03 | [#71190](https://github.com/vllm-project/vllm/pull/71190) | merged | [Inkling2] Warn when sharing KV across loop passes | `tests/models/inkling2/test_model.py`, `vllm/models/inkling2/nvidia/loop.py` |
| 2026-12-04 | [#67685](https://github.com/vllm-project/vllm/pull/67685) | merged | [ROCm][Model] Add Inkling 2 Small support on ROCm | `vllm/models/inkling2/amd/ops/sconv.py`, `vllm/models/inkling2/amd/ops/moe.py`, `vllm/models/inkling2/amd/ops/attention.py` |
| 2026-12-08 | [#71920](https://github.com/vllm-project/vllm/pull/71920) | merged | [Perf][Inkling2] Use head-tail block distribution and _tanh_approx in _blend_rms_norm_kernel (2-3% E2E gains on Inkling2 Mini on B200) | `vllm/models/inkling2/nvidia/ops/loop.py` |
| 2026-12-09 | [#73038](https://github.com/vllm-project/vllm/pull/73038) | merged | [Rust Frontend] Write the Inkling soft media placeholders in the native renderer | `rust/src/chat/src/renderer/inkling/mod.rs`, `rust/src/chat/src/renderer/inkling/tests.rs`, `rust/src/chat/src/renderer/inkling/fixtures/text_audio_output.txt` |
| 2026-12-10 | [#73186](https://github.com/vllm-project/vllm/pull/73186) | merged | [Model] Inkling 2: make weight updates reload directly | `tests/models/inkling2/test_moe.py`, `vllm/models/inkling2/nvidia/moe.py`, `vllm/models/inkling2/amd/model.py` |
| 2026-12-10 | [#70473](https://github.com/vllm-project/vllm/pull/70473) | merged | [Bugfix][Inkling2] Defer same-step prefix hits on short-conv state | `vllm/models/inkling/amd/sconv_swa_attn.py`, `vllm/models/inkling/nvidia/sconv_swa_attn.py` |
| 2026-12-11 | [#70848](https://github.com/vllm-project/vllm/pull/70848) | merged | [ROCm][Model] Inkling 2 mini | `vllm/models/inkling2/amd/ops/nvfp4_bmm.py`, `tests/models/inkling2/test_moe.py`, `vllm/models/inkling2/amd/loop.py` |
| 2026-12-12 | [#71803](https://github.com/vllm-project/vllm/pull/71803) | merged | [Perf][Model] Inkling 2: add the vision linear bias in the SM12x K-group kernels | `vllm/models/inkling2/nvidia/ops/linear.py`, `tests/models/inkling2/test_moe.py`, `vllm/models/inkling2/nvidia/vision.py` |
| 2026-12-14 | [#74131](https://github.com/vllm-project/vllm/pull/74131) | merged | [Bugfix][Model] Inkling 2: back test_bmm operands like production | `tests/models/inkling2/test_moe.py` |
| 2026-12-15 | [#70799](https://github.com/vllm-project/vllm/pull/70799) | merged | [Bugfix][Quantization] Respect explicit quantization methods on Inkling2 checkpoints | `tests/models/inkling2/test_model.py`, `vllm/models/inkling2/quant_config.py`, `vllm/models/inkling2/configs.py` |
| 2026-12-17 | [#69444](https://github.com/vllm-project/vllm/pull/69444) | merged | [Core][Inkling2] Back only readable conv history in the KV cache | `tests/models/inkling2/test_core_ops.py`, `tests/models/inkling2/test_model.py`, `tests/models/inkling2/test_allreduce.py` |
| 2026-12-20 | [#73119](https://github.com/vllm-project/vllm/pull/73119) | merged | [Bugfix][Inkling2] Rename SM107 expert GEMM kernel keys to the FlashI… | `vllm/models/inkling2/nvidia/ops/trtllm_bmm.py` |
| 2026-12-21 | [#75723](https://github.com/vllm-project/vllm/pull/75723) | merged | [Bugfix][Test] Inkling 2: compare the SM12x low-latency GEMM with a float32 reference at both shapes | `tests/models/inkling2/test_core_ops.py` |
| 2026-12-24 | [#70465](https://github.com/vllm-project/vllm/pull/70465) | merged | [Perf][Inkling2] Use native MXFP8 for SM12x expert GEMMs | `tests/models/inkling2/test_moe.py`, `vllm/models/inkling2/nvidia/ops/moe_sm120.py` |
| 2026-12-24 | [#69767](https://github.com/vllm-project/vllm/pull/69767) | merged | [Kernel][Perf] Inkling2: NVFP4 experts on SM90 DeepGEMM Mega MoE | `tests/models/inkling2/test_mega_moe.py`, `vllm/models/inkling2/nvidia/ops/moe_sm90_mega.py`, `vllm/models/inkling2/nvidia/moe.py` |

## Per-PR Diff Audit Cards

### PR #48799 - [Model] Add Inkling model support [1/N]

- Link: https://github.com/vllm-project/vllm/pull/48799
- Status/date: merged / 2026-07-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/inkling/test_contract_validation.py`, `tests/models/inkling/test_fa4_rel_attention.py`, `tests/models/inkling/test_fa4_warmup.py`, `tests/models/inkling/test_mm_towers.py`, `tests/models/inkling/test_moe_weight_layout.py` and 37 files; associated commits `6570c9800cda`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 95 files, +12137/-62, 12887 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling/nvidia/ops/qkvr_prep.py` added +918/-0 (918 lines); hunks: -0,0 +1,918; symbols: _rel_proj_low_latency_kernel, _rel_proj_throughput_kernel, use_rel_proj_throughput, qkvr_rel_proj, touching `_rel_proj_low_latency_kernel, _rel_proj_throughput_kernel, use_rel_proj_throughput`; `vllm/models/inkling/nvidia/ops/lamport.py` added +766/-0 (766 lines); hunks: -0,0 +1,766; symbols: _pack_bf16_pairs, _unpack_bf16_pairs, _wait_pairs, _publish_input_kernel, touching `_pack_bf16_pairs, _unpack_bf16_pairs, _wait_pairs`; `vllm/models/inkling/nvidia/model.py` added +678/-0 (678 lines); hunks: -0,0 +1,678; symbols: _layer_id, _sconv_add_norm, InklingDecoderLayer, __init__, touching `_layer_id, _sconv_add_norm, InklingDecoderLayer`; `vllm/models/inkling/nvidia/moe.py` added +578/-0 (578 lines); hunks: -0,0 +1,578; symbols: _linear_with_fp32_out, _inkling_gate_select_kernel, inkling_gate_select, InklingGate, touching `_linear_with_fp32_out, _inkling_gate_select_kernel, inkling_gate_select`.
- Code diff details:
  - `vllm/models/inkling/nvidia/ops/qkvr_prep.py` added +918/-0 (918 lines); hunks: -0,0 +1,918; symbols: _rel_proj_low_latency_kernel, _rel_proj_throughput_kernel, use_rel_proj_throughput, qkvr_rel_proj
  - `vllm/models/inkling/nvidia/ops/lamport.py` added +766/-0 (766 lines); hunks: -0,0 +1,766; symbols: _pack_bf16_pairs, _unpack_bf16_pairs, _wait_pairs, _publish_input_kernel
  - `vllm/models/inkling/nvidia/model.py` added +678/-0 (678 lines); hunks: -0,0 +1,678; symbols: _layer_id, _sconv_add_norm, InklingDecoderLayer, __init__
  - `vllm/models/inkling/nvidia/moe.py` added +578/-0 (578 lines); hunks: -0,0 +1,578; symbols: _linear_with_fp32_out, _inkling_gate_select_kernel, inkling_gate_select, InklingGate
  - `vllm/transformers_utils/processors/inkling.py` added +504/-0 (504 lines); hunks: -0,0 +1,504; symbols: _validate_image_rescale, _scaled_image_dimensions, scale, _load_image_bytes
- Key code excerpts:

```diff
diff -- vllm/models/inkling/nvidia/ops/qkvr_prep.py
@@ -0,0 +1,918 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import torch
+from vllm.triton_utils import tl, triton
+from vllm.utils.torch_utils import aux_stream
+LOW_BLOCK_M = 32
diff -- vllm/models/inkling/nvidia/ops/lamport.py
@@ -0,0 +1,766 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Deadlock-free fused RS + short-conv + AG + residual + RMSNorm.
+The public integration surface is ``LamportRSConv.rs_sconv_ag_add_norm``.
+Liveness
+--------
diff -- vllm/models/inkling/nvidia/model.py
@@ -0,0 +1,678 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling/nvidia/ops/qkvr_prep.py` added +918/-0; `vllm/models/inkling/nvidia/ops/lamport.py` added +766/-0; `vllm/models/inkling/nvidia/model.py` added +678/-0; `vllm/models/inkling/nvidia/moe.py` added +578/-0; `vllm/transformers_utils/processors/inkling.py` added +504/-0; `vllm/models/inkling/configs.py` added +373/-0
  - tests: `tests/models/inkling/test_fa4_rel_attention.py` added +381/-0
- Risk and verification: The diff ships test coverage in `rust/src/chat/tests/roundtrip.rs`, `tests/kernels/test_ll_bf16_gemm.py`, `tests/models/inkling/test_contract_validation.py`, `tests/models/inkling/test_fa4_rel_attention.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #48822 - [Model] Add PW CUDA graph support for Inkling [2/N]

- Link: https://github.com/vllm-project/vllm/pull/48822
- Status/date: merged / 2026-07-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/inkling/test_contract_validation.py`, `vllm/models/inkling/nvidia/attention.py`, `vllm/models/inkling/nvidia/ops/sconv.py`, `vllm/models/inkling/nvidia/sconv_swa_attn.py`, `vllm/models/inkling/nvidia/short_conv.py`; associated commits `251f7e478e8e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +98/-32, 280 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/inkling/test_contract_validation.py` modified +5/-5 (10 lines); hunks: -34,17 +34,17 @@ def test_inkling_raw_2d_audio_is_rejected_as_ambiguous():; symbols: test_inkling_raw_2d_audio_is_rejected_as_ambiguous, test_inkling_supports_full_decode_only_cudagraphs, test_inkling_supports_piecewise_cudagraphs, touching `test_inkling_raw_2d_audio_is_rejected_as_ambiguous, test_inkling_supports_full_decode_only_cudagraphs, test_inkling_supports_piecewise_cudagraphs`; `vllm/models/inkling/nvidia/ops/sconv.py` modified +4/-4 (8 lines); hunks: -21,8 +21,8; -167,8 +167,8 @@ def fused_sconv(; symbols: fused_sconv, touching `fused_sconv`; `vllm/models/inkling/nvidia/sconv_swa_attn.py` modified +1/-3 (4 lines); hunks: -49,9 +49,7 @@ class InklingSconvMetadata(AttentionMetadata):; symbols: InklingSconvMetadata, InklingSconvMetadataBuilder, __init__, touching `InklingSconvMetadata, InklingSconvMetadataBuilder, __init__`; `vllm/models/inkling/nvidia/short_conv.py` modified +2/-2 (4 lines); hunks: -17,8 +17,8.
- Code diff details:
  - `tests/models/inkling/test_contract_validation.py` modified +5/-5 (10 lines); hunks: -34,17 +34,17 @@ def test_inkling_raw_2d_audio_is_rejected_as_ambiguous():; symbols: test_inkling_raw_2d_audio_is_rejected_as_ambiguous, test_inkling_supports_full_decode_only_cudagraphs, test_inkling_supports_piecewise_cudagraphs
  - `vllm/models/inkling/nvidia/ops/sconv.py` modified +4/-4 (8 lines); hunks: -21,8 +21,8; -167,8 +167,8 @@ def fused_sconv(; symbols: fused_sconv
  - `vllm/models/inkling/nvidia/sconv_swa_attn.py` modified +1/-3 (4 lines); hunks: -49,9 +49,7 @@ class InklingSconvMetadata(AttentionMetadata):; symbols: InklingSconvMetadata, InklingSconvMetadataBuilder, __init__
  - `vllm/models/inkling/nvidia/short_conv.py` modified +2/-2 (4 lines); hunks: -17,8 +17,8
  - `vllm/models/inkling/nvidia/attention.py` modified +2/-0 (2 lines); hunks: -7,6 +7,7; -286,6 +287,7 @@ def forward(; symbols: forward, _attention
- Key code excerpts:

```diff
diff -- tests/models/inkling/test_contract_validation.py
@@ -34,17 +34,17 @@ def test_inkling_raw_2d_audio_is_rejected_as_ambiguous():
-def test_inkling_supports_full_decode_only_cudagraphs():
+def test_inkling_supports_piecewise_cudagraphs():
-    assert support(None, None) == AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
+    assert support(None, None) == AttentionCGSupport.UNIFORM_BATCH
-        cudagraph_mode=CUDAGraphMode.FULL,
+        cudagraph_mode=CUDAGraphMode.PIECEWISE,
diff -- vllm/models/inkling/nvidia/ops/sconv.py
@@ -21,8 +21,8 @@
-decode path replays correctly under a full CUDA graph without any
-data-dependent shape or branch.
+path replays correctly under eager, breakable PIECEWISE, and FULL cudagraphs
+without any data-dependent shape or branch.
@@ -167,8 +167,8 @@ def fused_sconv(
-    it is race-free in one launch for prefill / decode / spec and supports full
diff -- vllm/models/inkling/nvidia/sconv_swa_attn.py
@@ -49,9 +49,7 @@ class InklingSconvMetadata(AttentionMetadata):
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/inkling/test_contract_validation.py` modified +5/-5
  - runtime: `vllm/models/inkling/nvidia/ops/sconv.py` modified +4/-4; `vllm/models/inkling/nvidia/sconv_swa_attn.py` modified +1/-3; `vllm/models/inkling/nvidia/short_conv.py` modified +2/-2; `vllm/models/inkling/nvidia/attention.py` modified +2/-0
- Risk and verification: The diff ships test coverage in `tests/models/inkling/test_contract_validation.py`, `tests/v1/cudagraph/test_breakable_cudagraph.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #48858 - [Model] Add Hopper FA4 relative attention for Inkling

- Link: https://github.com/vllm-project/vllm/pull/48858
- Status/date: merged / 2026-07-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/inkling/test_fa4_rel_attention.py`, `vllm/models/inkling/nvidia/ops/fa4_rel_attention.py`; associated commits `f61163e6c736`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +109/-5, 195 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling/nvidia/ops/fa4_rel_attention.py` modified +62/-5 (67 lines); hunks: -2,6 +2,10; -12,6 +16,47 @@ def bucket_max_seqlen_q(max_seqlen_q: int) -> int:; symbols: bucket_max_seqlen_q, _use_sheared_bias, _get_score_mod, score_mod_rel_bias, touching `bucket_max_seqlen_q, _use_sheared_bias, _get_score_mod`; `tests/models/inkling/test_fa4_rel_attention.py` modified +47/-0 (47 lines); hunks: -13,6 +13,8; -21,6 +23,7; symbols: test_num_splits_hopper_is_unsplit, test_sheared_bias_architecture_selection, blackwell_platform, _run_case, touching `test_num_splits_hopper_is_unsplit, test_sheared_bias_architecture_selection, blackwell_platform`.
- Code diff details:
  - `vllm/models/inkling/nvidia/ops/fa4_rel_attention.py` modified +62/-5 (67 lines); hunks: -2,6 +2,10; -12,6 +16,47 @@ def bucket_max_seqlen_q(max_seqlen_q: int) -> int:; symbols: bucket_max_seqlen_q, _use_sheared_bias, _get_score_mod, score_mod_rel_bias
  - `tests/models/inkling/test_fa4_rel_attention.py` modified +47/-0 (47 lines); hunks: -13,6 +13,8; -21,6 +23,7; symbols: test_num_splits_hopper_is_unsplit, test_sheared_bias_architecture_selection, blackwell_platform, _run_case
- Key code excerpts:

```diff
diff -- vllm/models/inkling/nvidia/ops/fa4_rel_attention.py
@@ -2,6 +2,10 @@
+from collections.abc import Callable
+from functools import cache
+from typing import Any
@@ -12,6 +16,47 @@ def bucket_max_seqlen_q(max_seqlen_q: int) -> int:
+@cache
+def _use_sheared_bias() -> bool:
diff -- tests/models/inkling/test_fa4_rel_attention.py
@@ -13,6 +13,8 @@
+import importlib
@@ -21,6 +23,7 @@
+    _use_sheared_bias,
@@ -78,6 +81,23 @@ def test_num_splits_hopper_is_unsplit(monkeypatch):
+@pytest.mark.parametrize(
+    ("major", "expected"),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling/nvidia/ops/fa4_rel_attention.py` modified +62/-5
  - tests: `tests/models/inkling/test_fa4_rel_attention.py` modified +47/-0
- Risk and verification: The diff ships test coverage in `tests/models/inkling/test_fa4_rel_attention.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #48869 - [Model] Add Inkling MTP=1 support [3/N]

- Link: https://github.com/vllm-project/vllm/pull/48869
- Status/date: merged / 2026-07-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/inkling/test_contract_validation.py`, `tests/models/inkling/test_mtp_input_fusion.py`, `vllm/models/inkling/__init__.py`, `vllm/models/inkling/configs.py`, `vllm/models/inkling/nvidia/model.py` and 7 files; associated commits `fb5ec0dc9edf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +710/-6, 854 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling/nvidia/mtp.py` added +408/-0 (408 lines); hunks: -0,0 +1,408; symbols: _mtp_depth_from_name, InklingMTPDepthLayer, __init__, forward, touching `_mtp_depth_from_name, InklingMTPDepthLayer, __init__`; `tests/models/inkling/test_mtp_input_fusion.py` added +106/-0 (106 lines); hunks: -0,0 +1,106; symbols: _ref, test_embed_dual_rmsnorm_cat, test_embed_rmsnorm, touching `_ref, test_embed_dual_rmsnorm_cat, test_embed_rmsnorm`; `vllm/models/inkling/nvidia/ops/norm.py` modified +99/-0 (99 lines); hunks: -268,6 +268,105 @@ def embed_rmsnorm(; symbols: embed_rmsnorm, _embed_dual_rmsnorm_cat_kernel, embed_dual_rmsnorm_cat, rmsnorm, touching `embed_rmsnorm, _embed_dual_rmsnorm_cat_kernel, embed_dual_rmsnorm_cat`; `vllm/models/inkling/nvidia/model.py` modified +14/-5 (19 lines); hunks: -123,6 +123,7 @@ def __init__(; -161,7 +162,7 @@ def __init__(; symbols: __init__, forward, InklingReplicatedEmbedding, touching `__init__, forward, InklingReplicatedEmbedding`.
- Code diff details:
  - `vllm/models/inkling/nvidia/mtp.py` added +408/-0 (408 lines); hunks: -0,0 +1,408; symbols: _mtp_depth_from_name, InklingMTPDepthLayer, __init__, forward
  - `tests/models/inkling/test_mtp_input_fusion.py` added +106/-0 (106 lines); hunks: -0,0 +1,106; symbols: _ref, test_embed_dual_rmsnorm_cat, test_embed_rmsnorm
  - `vllm/models/inkling/nvidia/ops/norm.py` modified +99/-0 (99 lines); hunks: -268,6 +268,105 @@ def embed_rmsnorm(; symbols: embed_rmsnorm, _embed_dual_rmsnorm_cat_kernel, embed_dual_rmsnorm_cat, rmsnorm
  - `vllm/models/inkling/nvidia/model.py` modified +14/-5 (19 lines); hunks: -123,6 +123,7 @@ def __init__(; -161,7 +162,7 @@ def __init__(; symbols: __init__, forward, InklingReplicatedEmbedding
  - `vllm/models/inkling/__init__.py` modified +6/-0 (6 lines); hunks: -7,14 +7,20; symbols: __getattr__
- Key code excerpts:

```diff
diff -- vllm/models/inkling/nvidia/mtp.py
@@ -0,0 +1,408 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Inkling MTP (Multi-Token Prediction) draft model (NVIDIA).
+Implements the first MTP depth from the reference ``mtp_model.py`` shipped with
+the checkpoint. It owns ``hidden_norm`` / ``embed_norm`` RMSNorms, a ``2H -> H``
+input projection, and a full Inkling transformer block with a dense bf16 MLP.
diff -- tests/models/inkling/test_mtp_input_fusion.py
@@ -0,0 +1,106 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Bit-exactness tests for the fused MTP depth-layer input kernel.
+``embed_dual_rmsnorm_cat`` must match the unfused module sequence exactly:
+each rmsnorm computes in fp32 and rounds to bf16 at the same points as the
+vendored ``rmsnorm`` kernel (including the bf16 round-trip between the
diff -- vllm/models/inkling/nvidia/ops/norm.py
@@ -268,6 +268,105 @@ def embed_rmsnorm(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling/nvidia/mtp.py` added +408/-0; `vllm/models/inkling/nvidia/ops/norm.py` modified +99/-0; `vllm/models/inkling/nvidia/model.py` modified +14/-5; `vllm/models/inkling/__init__.py` modified +6/-0; `vllm/models/inkling/configs.py` modified +6/-0
  - tests: `tests/models/inkling/test_mtp_input_fusion.py` added +106/-0; `tests/models/inkling/test_contract_validation.py` modified +5/-0
- Risk and verification: The diff ships test coverage in `tests/config/test_speculative_draft_hf_overrides.py`, `tests/models/inkling/test_contract_validation.py`, `tests/models/inkling/test_mtp_input_fusion.py`, `tests/models/registry.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #48884 - [Model] Add Inkling LoRA support [4/N]

- Link: https://github.com/vllm-project/vllm/pull/48884
- Status/date: merged / 2026-07-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/inkling/test_moe_weight_layout.py`, `vllm/models/inkling/nvidia/logits_processor.py`, `vllm/models/inkling/nvidia/model.py`, `vllm/models/inkling/nvidia/moe.py`; associated commits `f3e9497e921a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +338/-48, 659 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling/nvidia/moe.py` modified +71/-1 (72 lines); hunks: -343,6 +343,71 @@ def forward(self, x: torch.Tensor, gammas: torch.Tensor) ->...; -417,7 +482,12 @@ def __init__(; symbols: forward, InklingSinkExpertsLinear, __init__, _gamma_expand, touching `forward, InklingSinkExpertsLinear, __init__`; `vllm/lora/layers/fused_moe.py` modified +51/-15 (66 lines); hunks: -57,6 +57,9 @@ def __init__(self, base_layer: MoERunner) -> None:; -150,10 +153,21 @@ def _build_lora_context(self):; symbols: __init__, _build_lora_context, _w13_a_num_experts, _w2_b_num_experts, touching `__init__, _build_lora_context, _w13_a_num_experts`; `vllm/models/inkling/nvidia/logits_processor.py` modified +57/-1 (58 lines); hunks: -1,6 +1,22; -47,6 +63,46 @@ def forward(; symbols: forward, _lora_forward, _base_forward, touching `forward, _lora_forward, _base_forward`; `tests/models/inkling/test_moe_weight_layout.py` modified +25/-0 (25 lines); hunks: -6,7 +6,9; -62,6 +64,29 @@ def fake_ll_bf16_gemm(x, weight):; symbols: fake_ll_bf16_gemm, test_gate_is_not_a_lora_target, test_custom_embedding_is_not_a_lora_target, test_moe_loads_calibrated_input_scale, touching `fake_ll_bf16_gemm, test_gate_is_not_a_lora_target, test_custom_embedding_is_not_a_lora_target`.
- Code diff details:
  - `vllm/models/inkling/nvidia/moe.py` modified +71/-1 (72 lines); hunks: -343,6 +343,71 @@ def forward(self, x: torch.Tensor, gammas: torch.Tensor) ->...; -417,7 +482,12 @@ def __init__(; symbols: forward, InklingSinkExpertsLinear, __init__, _gamma_expand
  - `vllm/lora/layers/fused_moe.py` modified +51/-15 (66 lines); hunks: -57,6 +57,9 @@ def __init__(self, base_layer: MoERunner) -> None:; -150,10 +153,21 @@ def _build_lora_context(self):; symbols: __init__, _build_lora_context, _w13_a_num_experts, _w2_b_num_experts
  - `vllm/models/inkling/nvidia/logits_processor.py` modified +57/-1 (58 lines); hunks: -1,6 +1,22; -47,6 +63,46 @@ def forward(; symbols: forward, _lora_forward, _base_forward
  - `tests/models/inkling/test_moe_weight_layout.py` modified +25/-0 (25 lines); hunks: -6,7 +6,9; -62,6 +64,29 @@ def fake_ll_bf16_gemm(x, weight):; symbols: fake_ll_bf16_gemm, test_gate_is_not_a_lora_target, test_custom_embedding_is_not_a_lora_target, test_moe_loads_calibrated_input_scale
  - `vllm/models/inkling/nvidia/model.py` modified +11/-1 (12 lines); hunks: -24,6 +24,7; -360,7 +361,7 @@ def forward(; symbols: forward, _TmlForCausalLMBase
- Key code excerpts:

```diff
diff -- vllm/models/inkling/nvidia/moe.py
@@ -343,6 +343,71 @@ def forward(self, x: torch.Tensor, gammas: torch.Tensor) -> torch.Tensor:
+class InklingSinkExpertsLinear(nn.Module):
+    """LoRA-capable implementation of the Inkling sink experts."""
+    def __init__(
+        self,
+        n_experts: int,
+        d_model: int,
diff -- vllm/lora/layers/fused_moe.py
@@ -57,6 +57,9 @@ def __init__(self, base_layer: MoERunner) -> None:
+        # Set from lora_config.enable_moe_shared_loras in create_lora_weights.
+        # When True, w13 lora_A and w2 lora_B are stored once for all experts.
+        self.enable_moe_shared_loras = False
@@ -150,10 +153,21 @@ def _build_lora_context(self):
+            enable_moe_shared_loras=self.enable_moe_shared_loras,
+    @property
diff -- vllm/models/inkling/nvidia/logits_processor.py
@@ -1,6 +1,22 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling/nvidia/moe.py` modified +71/-1; `vllm/lora/layers/fused_moe.py` modified +51/-15; `vllm/models/inkling/nvidia/logits_processor.py` modified +57/-1; `vllm/models/inkling/nvidia/model.py` modified +11/-1
  - tests: `tests/models/inkling/test_moe_weight_layout.py` modified +25/-0
- Risk and verification: The diff ships test coverage in `tests/models/inkling/test_moe_weight_layout.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #48990 - [Model] Use standard ModelOpt config for Inkling NVFP4

- Link: https://github.com/vllm-project/vllm/pull/48990
- Status/date: merged / 2026-07-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/inkling/test_moe_weight_layout.py`, `vllm/models/inkling/nvidia/model.py`, `vllm/models/inkling/nvidia/moe.py`, `vllm/models/inkling/nvidia/mtp.py`; associated commits `02c01f442b8b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +56/-110, 309 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling/nvidia/moe.py` modified +5/-28 (33 lines); hunks: -43,20 +43,19; -412,10 +411,9 @@ class InklingMoE(nn.Module):; symbols: _linear_with_fp32_out, InklingMoE, __init__, touching `_linear_with_fp32_out, InklingMoE, __init__`; `tests/models/inkling/test_moe_weight_layout.py` modified +25/-0 (25 lines); hunks: -7,6 +7,7; -87,6 +88,30 @@ def test_custom_embedding_is_not_a_lora_target() -> None:; symbols: test_custom_embedding_is_not_a_lora_target, test_inkling_mapper_maps_modelopt_exclusions, test_moe_loads_calibrated_input_scale, touching `test_custom_embedding_is_not_a_lora_target, test_inkling_mapper_maps_modelopt_exclusions, test_moe_loads_calibrated_input_scale`; `vllm/models/inkling/nvidia/model.py` modified +2/-15 (17 lines); hunks: -47,7 +47,6; -123,7 +122,6 @@ def __init__(; symbols: __init__, get_layer, touching `__init__, get_layer`; `vllm/models/inkling/nvidia/mtp.py` modified +0/-1 (1 lines); hunks: -73,7 +73,6 @@ def __init__(self, config: InklingModelConfig, prefix: str, is...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/models/inkling/nvidia/moe.py` modified +5/-28 (33 lines); hunks: -43,20 +43,19; -412,10 +411,9 @@ class InklingMoE(nn.Module):; symbols: _linear_with_fp32_out, InklingMoE, __init__
  - `tests/models/inkling/test_moe_weight_layout.py` modified +25/-0 (25 lines); hunks: -7,6 +7,7; -87,6 +88,30 @@ def test_custom_embedding_is_not_a_lora_target() -> None:; symbols: test_custom_embedding_is_not_a_lora_target, test_inkling_mapper_maps_modelopt_exclusions, test_moe_loads_calibrated_input_scale
  - `vllm/models/inkling/nvidia/model.py` modified +2/-15 (17 lines); hunks: -47,7 +47,6; -123,7 +122,6 @@ def __init__(; symbols: __init__, get_layer
  - `vllm/models/inkling/nvidia/mtp.py` modified +0/-1 (1 lines); hunks: -73,7 +73,6 @@ def __init__(self, config: InklingModelConfig, prefix: str, is...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/models/inkling/nvidia/moe.py
@@ -43,20 +43,19 @@
-from ..nvfp4 import FLOAT4_E2M1_MAX, FLOAT8_E4M3_MAX
-    from ..nvfp4 import InklingNvfp4Config
+    from vllm.model_executor.layers.quantization import QuantizationConfig
+_NVFP4_INPUT_SCALE_DENOMINATOR = torch.finfo(torch.float8_e4m3fn).max * 6.0
@@ -412,10 +411,9 @@ class InklingMoE(nn.Module):
-        layer_id: int,
diff -- tests/models/inkling/test_moe_weight_layout.py
@@ -7,6 +7,7 @@
+from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config
@@ -87,6 +88,30 @@ def test_custom_embedding_is_not_a_lora_target() -> None:
+def test_inkling_mapper_maps_modelopt_exclusions() -> None:
+    quant_config = ModelOptNvFp4Config.from_config(
+        {
+            "quantization": {
diff -- vllm/models/inkling/nvidia/model.py
@@ -47,7 +47,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling/nvidia/moe.py` modified +5/-28; `vllm/models/inkling/nvidia/model.py` modified +2/-15; `vllm/models/inkling/nvidia/mtp.py` modified +0/-1
  - tests: `tests/models/inkling/test_moe_weight_layout.py` modified +25/-0
- Risk and verification: The diff ships test coverage in `tests/config/test_model_arch_config.py`, `tests/models/inkling/test_moe_weight_layout.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #49485 - [Bugfix][Model] Remove SciPy dependency from Inkling scale planning

- Link: https://github.com/vllm-project/vllm/pull/49485
- Status/date: merged / 2026-07-23
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/inkling/test_contract_validation.py`, `vllm/models/inkling/common/towers.py`; associated commits `4080263bb2c5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +32/-2, 69 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/inkling/test_contract_validation.py` modified +17/-0 (17 lines); hunks: -6,6 +6,7; -17,6 +18,22; symbols: test_vision_scale_plan_matches_released_config, test_vision_scale_plan_breaks_assignment_ties_in_order, touching `test_vision_scale_plan_matches_released_config, test_vision_scale_plan_breaks_assignment_ties_in_order`; `vllm/models/inkling/common/towers.py` modified +15/-2 (17 lines); hunks: -9,6 +9,7; -45,6 +46,20 @@ def _prime_factors(n: int) -> list[int]:; symbols: _prime_factors, linear_sum_assignment, plan_out_scales, _round_up, touching `_prime_factors, linear_sum_assignment, plan_out_scales`.
- Code diff details:
  - `tests/models/inkling/test_contract_validation.py` modified +17/-0 (17 lines); hunks: -6,6 +6,7; -17,6 +18,22; symbols: test_vision_scale_plan_matches_released_config, test_vision_scale_plan_breaks_assignment_ties_in_order
  - `vllm/models/inkling/common/towers.py` modified +15/-2 (17 lines); hunks: -9,6 +9,7; -45,6 +46,20 @@ def _prime_factors(n: int) -> list[int]:; symbols: _prime_factors, linear_sum_assignment, plan_out_scales, _round_up
- Key code excerpts:

```diff
diff -- tests/models/inkling/test_contract_validation.py
@@ -6,6 +6,7 @@
+from vllm.models.inkling.common.towers import plan_out_scales
@@ -17,6 +18,22 @@
+def test_vision_scale_plan_matches_released_config():
+    assert plan_out_scales(2, 40, 4) == [
+        (1, 1, 1, 3),
+        (1, 5, 5, 128),
diff -- vllm/models/inkling/common/towers.py
@@ -9,6 +9,7 @@
+from itertools import combinations
@@ -45,6 +46,20 @@ def _prime_factors(n: int) -> list[int]:
+def linear_sum_assignment(
+    cost_matrix: np.ndarray,
+) -> tuple[np.ndarray, np.ndarray]:
+    """Implement SciPy's assignment for Inkling's ordered L1 cost matrix."""
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/inkling/test_contract_validation.py` modified +17/-0
  - runtime: `vllm/models/inkling/common/towers.py` modified +15/-2
- Risk and verification: The diff ships test coverage in `tests/models/inkling/test_contract_validation.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #49487 - [Performance][Model] Avoid transient Inkling result allocations (performance, and OOM prevention on smaller memory configurations)

- Link: https://github.com/vllm-project/vllm/pull/49487
- Status/date: merged / 2026-07-23
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/inkling/nvidia/mlp.py`, `vllm/models/inkling/nvidia/moe.py`; associated commits `9a698f3255a7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +2/-2, 17 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling/nvidia/mlp.py` modified +1/-1 (2 lines); hunks: -58,6 +58,6 @@ def forward(self, x: torch.Tensor) -> torch.Tensor:; symbols: forward, touching `forward`; `vllm/models/inkling/nvidia/moe.py` modified +1/-1 (2 lines); hunks: -528,7 +528,7 @@ def forward(self, x: torch.Tensor) -> torch.Tensor | None:; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/models/inkling/nvidia/mlp.py` modified +1/-1 (2 lines); hunks: -58,6 +58,6 @@ def forward(self, x: torch.Tensor) -> torch.Tensor:; symbols: forward
  - `vllm/models/inkling/nvidia/moe.py` modified +1/-1 (2 lines); hunks: -528,7 +528,7 @@ def forward(self, x: torch.Tensor) -> torch.Tensor | None:; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/models/inkling/nvidia/mlp.py
@@ -58,6 +58,6 @@ def forward(self, x: torch.Tensor) -> torch.Tensor:
-            x = x * self.global_scale
+            x.mul_(self.global_scale)
diff -- vllm/models/inkling/nvidia/moe.py
@@ -528,7 +528,7 @@ def forward(self, x: torch.Tensor) -> torch.Tensor | None:
-        return out + sink_out
+        return out.add_(sink_out)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling/nvidia/mlp.py` modified +1/-1; `vllm/models/inkling/nvidia/moe.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/inkling/nvidia/mlp.py`, `vllm/models/inkling/nvidia/moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #49258 - [Model] Support llm-compressor Inkling NVFP4 weights

- Link: https://github.com/vllm-project/vllm/pull/49258
- Status/date: merged / 2026-07-24
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/inkling/test_moe_weight_layout.py`, `vllm/models/inkling/nvidia/model.py`, `vllm/models/inkling/nvidia/moe.py`; associated commits `d65acd83d87b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +83/-10, 133 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/inkling/test_moe_weight_layout.py` modified +55/-0 (55 lines); hunks: -112,6 +112,30 @@ def test_inkling_mapper_maps_modelopt_exclusions() -> None:; -132,6 +156,37 @@ def test_moe_loads_calibrated_input_scale(projection: str,...; symbols: test_inkling_mapper_maps_modelopt_exclusions, test_inkling_mapper_maps_compressed_tensors_expert_params, test_moe_loads_calibrated_input_scale, test_moe_loads_compressed_tensors_global_scale, touching `test_inkling_mapper_maps_modelopt_exclusions, test_inkling_mapper_maps_compressed_tensors_expert_params, test_moe_loads_calibrated_input_scale`; `vllm/models/inkling/nvidia/moe.py` modified +18/-9 (27 lines); hunks: -10,11 +10,10; -575,11 +574,21 @@ def load_expert_weight(self, name: str, weight: torch.Tens...; symbols: load_expert_weight, touching `load_expert_weight`; `vllm/models/inkling/nvidia/model.py` modified +10/-1 (11 lines); hunks: -378,11 +378,20 @@ class _TmlForCausalLMBase(nn.Module, SupportsPP, SupportsL...; symbols: _TmlForCausalLMBase, touching `_TmlForCausalLMBase`.
- Code diff details:
  - `tests/models/inkling/test_moe_weight_layout.py` modified +55/-0 (55 lines); hunks: -112,6 +112,30 @@ def test_inkling_mapper_maps_modelopt_exclusions() -> None:; -132,6 +156,37 @@ def test_moe_loads_calibrated_input_scale(projection: str,...; symbols: test_inkling_mapper_maps_modelopt_exclusions, test_inkling_mapper_maps_compressed_tensors_expert_params, test_moe_loads_calibrated_input_scale, test_moe_loads_compressed_tensors_global_scale
  - `vllm/models/inkling/nvidia/moe.py` modified +18/-9 (27 lines); hunks: -10,11 +10,10; -575,11 +574,21 @@ def load_expert_weight(self, name: str, weight: torch.Tens...; symbols: load_expert_weight
  - `vllm/models/inkling/nvidia/model.py` modified +10/-1 (11 lines); hunks: -378,11 +378,20 @@ class _TmlForCausalLMBase(nn.Module, SupportsPP, SupportsL...; symbols: _TmlForCausalLMBase
- Key code excerpts:

```diff
diff -- tests/models/inkling/test_moe_weight_layout.py
@@ -112,6 +112,30 @@ def test_inkling_mapper_maps_modelopt_exclusions() -> None:
+@pytest.mark.parametrize("projection", ["w13", "w2"])
+@pytest.mark.parametrize("nested", [False, True])
+@pytest.mark.parametrize(
+    "suffix",
+    [
+        "input_global_scale",
diff -- vllm/models/inkling/nvidia/moe.py
@@ -10,11 +10,10 @@
-NVFP4 routed experts reuse vLLM's ModelOpt NVFP4 fused-MoE method; excluded
-(bf16) layers fall back to the unquantized method. The checkpoint's fused
-stacked tensors (interleaved gate/up rows, ``.scale`` / ``.scale2`` /
-``.input_amax`` aux tensors) are translated to the standard per-expert loads
-in :meth:`InklingMoE.load_expert_weight`.
+NVFP4 routed experts reuse vLLM's fused-MoE methods; excluded (bf16) layers
diff -- vllm/models/inkling/nvidia/model.py
@@ -378,11 +378,20 @@ class _TmlForCausalLMBase(nn.Module, SupportsPP, SupportsLoRA):
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/inkling/test_moe_weight_layout.py` modified +55/-0
  - runtime: `vllm/models/inkling/nvidia/moe.py` modified +18/-9; `vllm/models/inkling/nvidia/model.py` modified +10/-1
- Risk and verification: The diff ships test coverage in `tests/models/inkling/test_moe_weight_layout.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #48841 - [ROCm] [Model] Enable TML inkling

- Link: https://github.com/vllm-project/vllm/pull/48841
- Status/date: merged / 2026-07-27
- Trace source: `git log --name-only -- <model-files>` found it through `benchmarks/kernels/benchmark_inkling_qkvr_prep.py`, `tests/models/inkling/rocm/conftest.py`, `tests/models/inkling/rocm/test_model_alignment.py`, `tests/models/inkling/rocm/test_mxfp4_load.py`, `tests/models/inkling/rocm/test_rel_attention.py` and 30 files; associated commits `0906123953a5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 33 files, +9213/-9, 9286 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling/amd/ops/gluon/rel_mha_decode_gfx950.py` added +1037/-0 (1037 lines); hunks: -0,0 +1,1037; symbols: AttentionConfig, __init__, AttentionProgram, create, touching `AttentionConfig, __init__, AttentionProgram`; `vllm/models/inkling/amd/ops/qkvr_prep.py` added +918/-0 (918 lines); hunks: -0,0 +1,918; symbols: _rel_proj_low_latency_kernel, _rel_proj_throughput_kernel, use_rel_proj_throughput, qkvr_rel_proj, touching `_rel_proj_low_latency_kernel, _rel_proj_throughput_kernel, use_rel_proj_throughput`; `vllm/models/inkling/amd/ops/gluon/rel_mha_extend_gfx950.py` added +760/-0 (760 lines); hunks: -0,0 +1,760; symbols: _select_extend_tile, ExtendConfig, __init__, ExtendProgram, touching `_select_extend_tile, ExtendConfig, __init__`; `vllm/models/inkling/amd/moe.py` added +693/-0 (693 lines); hunks: -0,0 +1,693; symbols: _linear_with_fp32_out, _inkling_gate_select_kernel, inkling_gate_select, InklingGate, touching `_linear_with_fp32_out, _inkling_gate_select_kernel, inkling_gate_select`.
- Code diff details:
  - `vllm/models/inkling/amd/ops/gluon/rel_mha_decode_gfx950.py` added +1037/-0 (1037 lines); hunks: -0,0 +1,1037; symbols: AttentionConfig, __init__, AttentionProgram, create
  - `vllm/models/inkling/amd/ops/qkvr_prep.py` added +918/-0 (918 lines); hunks: -0,0 +1,918; symbols: _rel_proj_low_latency_kernel, _rel_proj_throughput_kernel, use_rel_proj_throughput, qkvr_rel_proj
  - `vllm/models/inkling/amd/ops/gluon/rel_mha_extend_gfx950.py` added +760/-0 (760 lines); hunks: -0,0 +1,760; symbols: _select_extend_tile, ExtendConfig, __init__, ExtendProgram
  - `vllm/models/inkling/amd/moe.py` added +693/-0 (693 lines); hunks: -0,0 +1,693; symbols: _linear_with_fp32_out, _inkling_gate_select_kernel, inkling_gate_select, InklingGate
  - `vllm/models/inkling/amd/model.py` added +669/-0 (669 lines); hunks: -0,0 +1,669; symbols: _layer_id, _sconv_add_norm, InklingDecoderLayer, __init__
- Key code excerpts:

```diff
diff -- vllm/models/inkling/amd/ops/gluon/rel_mha_decode_gfx950.py
@@ -0,0 +1,1037 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
diff -- vllm/models/inkling/amd/ops/qkvr_prep.py
@@ -0,0 +1,918 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import torch
+from vllm.triton_utils import tl, triton
+from vllm.utils.torch_utils import aux_stream
+LOW_BLOCK_M = 32
diff -- vllm/models/inkling/amd/ops/gluon/rel_mha_extend_gfx950.py
@@ -0,0 +1,760 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling/amd/ops/gluon/rel_mha_decode_gfx950.py` added +1037/-0; `vllm/models/inkling/amd/ops/qkvr_prep.py` added +918/-0; `vllm/models/inkling/amd/ops/gluon/rel_mha_extend_gfx950.py` added +760/-0; `vllm/models/inkling/amd/moe.py` added +693/-0; `vllm/models/inkling/amd/model.py` added +669/-0; `vllm/models/inkling/amd/ops/fa4_rel_attention.py` added +438/-0
  - tests: `tests/models/inkling/rocm/test_rel_attention.py` added +425/-0
- Risk and verification: The diff ships test coverage in `tests/models/inkling/rocm/conftest.py`, `tests/models/inkling/rocm/test_model_alignment.py`, `tests/models/inkling/rocm/test_mxfp4_load.py`, `tests/models/inkling/rocm/test_rel_attention.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #48876 - [Model] Add Inkling compressed-tensors dynamic FP8 support

- Link: https://github.com/vllm-project/vllm/pull/48876
- Status/date: merged / 2026-07-29
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/inkling/test_moe_weight_layout.py`, `vllm/models/inkling/nvidia/moe.py`; associated commits `17a74b745b45`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +29/-0, 43 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/inkling/test_moe_weight_layout.py` modified +26/-0 (26 lines); hunks: -187,6 +187,32 @@ def test_moe_loads_compressed_tensors_global_scale(; symbols: test_moe_loads_compressed_tensors_global_scale, test_moe_loads_channelwise_scale_for_tp, test_sink_down_projection_is_packed_during_load, touching `test_moe_loads_compressed_tensors_global_scale, test_moe_loads_channelwise_scale_for_tp, test_sink_down_projection_is_packed_during_load`; `vllm/models/inkling/nvidia/moe.py` modified +3/-0 (3 lines); hunks: -589,6 +589,9 @@ def load_expert_weight(self, name: str, weight: torch.Tensor...; symbols: load_expert_weight, touching `load_expert_weight`.
- Code diff details:
  - `tests/models/inkling/test_moe_weight_layout.py` modified +26/-0 (26 lines); hunks: -187,6 +187,32 @@ def test_moe_loads_compressed_tensors_global_scale(; symbols: test_moe_loads_compressed_tensors_global_scale, test_moe_loads_channelwise_scale_for_tp, test_sink_down_projection_is_packed_during_load
  - `vllm/models/inkling/nvidia/moe.py` modified +3/-0 (3 lines); hunks: -589,6 +589,9 @@ def load_expert_weight(self, name: str, weight: torch.Tensor...; symbols: load_expert_weight
- Key code excerpts:

```diff
diff -- tests/models/inkling/test_moe_weight_layout.py
@@ -187,6 +187,32 @@ def test_moe_loads_compressed_tensors_global_scale(
+@pytest.mark.parametrize(("projection", "checkpoint_rows"), [("w13", 8), ("w2", 4)])
+def test_moe_loads_channelwise_scale_for_tp(
+    projection: str, checkpoint_rows: int
+) -> None:
+    param = torch.nn.Parameter(torch.empty(2, 4, 1))
+    experts = SimpleNamespace(
diff -- vllm/models/inkling/nvidia/moe.py
@@ -589,6 +589,9 @@ def load_expert_weight(self, name: str, weight: torch.Tensor) -> list[str]:
+        elif key == "w2_weight_scale" and weight.shape[-1] == 1:
+            # Per-output-channel scales are replicated across TP ranks.
+            param.data[lids] = weight[gids].to(device=param.device, dtype=param.dtype)
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/inkling/test_moe_weight_layout.py` modified +26/-0
  - runtime: `vllm/models/inkling/nvidia/moe.py` modified +3/-0
- Risk and verification: The diff ships test coverage in `tests/models/inkling/test_moe_weight_layout.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #50403 - [Frontend] Preserve bare Inkling text in Python and Rust parsers

- Link: https://github.com/vllm-project/vllm/pull/50403
- Status/date: merged / 2026-07-30
- Trace source: `git log --name-only -- <model-files>` found it through `tests/parser/engine/test_inkling.py`, `vllm/parser/inkling.py`; associated commits `629a938a9284`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +144/-18, 313 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/parser/engine/test_inkling.py` modified +29/-0 (29 lines); hunks: -178,6 +178,13 @@ def test_non_object_args_rejected(self):; -426,6 +433,28 @@ def test_generation_prompt_header_hides_tool_name(self, par...; symbols: test_non_object_args_rejected, TestNonStreaming, test_bare_text_after_model_opener, test_plain_text, touching `test_non_object_args_rejected, TestNonStreaming, test_bare_text_after_model_opener`; `vllm/parser/inkling.py` modified +1/-1 (2 lines); hunks: -268,7 +268,7 @@ def inkling_config() -> ParserEngineConfig:; symbols: inkling_config, touching `inkling_config`.
- Code diff details:
  - `tests/parser/engine/test_inkling.py` modified +29/-0 (29 lines); hunks: -178,6 +178,13 @@ def test_non_object_args_rejected(self):; -426,6 +433,28 @@ def test_generation_prompt_header_hides_tool_name(self, par...; symbols: test_non_object_args_rejected, TestNonStreaming, test_bare_text_after_model_opener, test_plain_text
  - `vllm/parser/inkling.py` modified +1/-1 (2 lines); hunks: -268,7 +268,7 @@ def inkling_config() -> ParserEngineConfig:; symbols: inkling_config
- Key code excerpts:

```diff
diff -- tests/parser/engine/test_inkling.py
@@ -178,6 +178,13 @@ def test_non_object_args_rejected(self):
+    @pytest.mark.parametrize("suffix", ["", END_MESSAGE, END_SAMPLING])
+    def test_bare_text_after_model_opener(self, parser, mock_request, suffix):
+        reasoning, content, tools = parser.parse(f"hello world{suffix}", mock_request)
+        assert reasoning is None
+        assert content == "hello world"
+        assert tools is None
diff -- vllm/parser/inkling.py
@@ -268,7 +268,7 @@ def inkling_config() -> ParserEngineConfig:
-            (),
+            (EventType.TEXT_CHUNK,),
```

- Extracted files (not manually reviewed):
  - tests: `tests/parser/engine/test_inkling.py` modified +29/-0
  - runtime: `vllm/parser/inkling.py` modified +1/-1
- Risk and verification: The diff ships test coverage in `tests/parser/engine/test_inkling.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #50697 - [Kernel][Inkling] Fuse shared-expert partial addition into the Lamport collective

- Link: https://github.com/vllm-project/vllm/pull/50697
- Status/date: merged / 2026-08-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/inkling/nvidia/model.py`, `vllm/models/inkling/nvidia/moe.py`, `vllm/models/inkling/nvidia/ops/lamport.py`; associated commits `edbc4969a76b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +48/-6, 180 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling/nvidia/ops/lamport.py` modified +25/-0 (25 lines); hunks: -88,15 +88,18 @@ def _wait_pairs(ptr, offsets, mask):; -120,6 +123,13 @@ def _publish_input_kernel(; symbols: _wait_pairs, _publish_input_kernel, rs_sconv_ag_add_norm, touching `_wait_pairs, _publish_input_kernel, rs_sconv_ag_add_norm`; `vllm/models/inkling/nvidia/model.py` modified +18/-5 (23 lines); hunks: -5,7 +5,7; -57,14 +57,16; symbols: _layer_id, _sconv_add_norm, forward, touching `_layer_id, _sconv_add_norm, forward`; `vllm/models/inkling/nvidia/moe.py` modified +5/-1 (6 lines); hunks: -501,7 +501,7 @@ def _select_routed(; -527,6 +527,10 @@ def forward(self, x: torch.Tensor) -> torch.Tensor | None:; symbols: _select_routed, forward, forward_partials, touching `_select_routed, forward, forward_partials`.
- Code diff details:
  - `vllm/models/inkling/nvidia/ops/lamport.py` modified +25/-0 (25 lines); hunks: -88,15 +88,18 @@ def _wait_pairs(ptr, offsets, mask):; -120,6 +123,13 @@ def _publish_input_kernel(; symbols: _wait_pairs, _publish_input_kernel, rs_sconv_ag_add_norm
  - `vllm/models/inkling/nvidia/model.py` modified +18/-5 (23 lines); hunks: -5,7 +5,7; -57,14 +57,16; symbols: _layer_id, _sconv_add_norm, forward
  - `vllm/models/inkling/nvidia/moe.py` modified +5/-1 (6 lines); hunks: -501,7 +501,7 @@ def _select_routed(; -527,6 +527,10 @@ def forward(self, x: torch.Tensor) -> torch.Tensor | None:; symbols: _select_routed, forward, forward_partials
- Key code excerpts:

```diff
diff -- vllm/models/inkling/nvidia/ops/lamport.py
@@ -88,15 +88,18 @@ def _wait_pairs(ptr, offsets, mask):
+    shared_ptr,
+    stride_shared_t,
+    HAS_SHARED: tl.constexpr,
@@ -120,6 +123,13 @@ def _publish_input_kernel(
+        if HAS_SHARED:
+            shared = tl.load(
diff -- vllm/models/inkling/nvidia/model.py
@@ -5,7 +5,7 @@
-from typing import Any
+from typing import Any, TypeAlias
@@ -57,14 +57,16 @@
+InklingDelta: TypeAlias = torch.Tensor | tuple[torch.Tensor, torch.Tensor]
-    delta: torch.Tensor,
+    delta: InklingDelta,
diff -- vllm/models/inkling/nvidia/moe.py
@@ -501,7 +501,7 @@ def _select_routed(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling/nvidia/ops/lamport.py` modified +25/-0; `vllm/models/inkling/nvidia/model.py` modified +18/-5; `vllm/models/inkling/nvidia/moe.py` modified +5/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/inkling/nvidia/model.py`, `vllm/models/inkling/nvidia/moe.py`, `vllm/models/inkling/nvidia/ops/lamport.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50806 - [ROCm] Restore Inkling MTP backend parity

- Link: https://github.com/vllm-project/vllm/pull/50806
- Status/date: merged / 2026-08-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/inkling/amd/mtp.py`; associated commits `33c50587d267`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +42/-13, 93 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling/amd/mtp.py` modified +42/-13 (55 lines); hunks: -2,9 +2,13; -54,6 +58,16 @@ def _mtp_depth_from_name(name: str) -> int | None:; symbols: _mtp_depth_from_name, _select_mtp_depth_count, InklingMTPDepthLayer, __init__, touching `_mtp_depth_from_name, _select_mtp_depth_count, InklingMTPDepthLayer`.
- Code diff details:
  - `vllm/models/inkling/amd/mtp.py` modified +42/-13 (55 lines); hunks: -2,9 +2,13; -54,6 +58,16 @@ def _mtp_depth_from_name(name: str) -> int | None:; symbols: _mtp_depth_from_name, _select_mtp_depth_count, InklingMTPDepthLayer, __init__
- Key code excerpts:

```diff
diff -- vllm/models/inkling/amd/mtp.py
@@ -2,9 +2,13 @@
-Implements the first MTP depth from the reference ``mtp_model.py`` shipped with
-the checkpoint. It owns ``hidden_norm`` / ``embed_norm`` RMSNorms, a ``2H -> H``
-input projection, and a full Inkling transformer block with a dense bf16 MLP.
+Mirrors the reference ``mtp_model.py`` shipped with the checkpoint: each MTP
+depth ``i`` owns ``hidden_norm`` / ``embed_norm`` RMSNorms, an ``input_proj``
+(``2H -> H``) and a full Inkling transformer block (dense bf16 MLP, with the
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling/amd/mtp.py` modified +42/-13
- Risk and verification: Runtime changes concentrate in `vllm/models/inkling/amd/mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #49876 - [Bugfix][Parser] Confirm reasoning end when an Inkling content block opens

- Link: https://github.com/vllm-project/vllm/pull/49876
- Status/date: merged / 2026-08-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/parser/engine/test_inkling.py`, `vllm/parser/inkling.py`; associated commits `1c1077c6cc43`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +57/-11, 137 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/parser/engine/test_inkling.py` modified +46/-5 (51 lines); hunks: -166,9 +166,13 @@ def _delegating(mock_tokenizer, tools=None):; -186,7 +190,14 @@ def _stream_delegating(parser, request, text, chunk_size, p...; symbols: _delegating, _stream_delegating, TestArgConverter, test_plain_text_non_streaming, touching `_delegating, _stream_delegating, TestArgConverter`; `vllm/parser/inkling.py` modified +11/-6 (17 lines); hunks: -189,9 +189,14 @@ def inkling_config() -> ParserEngineConfig:; -204,11 +209,11 @@ def inkling_config() -> ParserEngineConfig:; symbols: inkling_config, touching `inkling_config`.
- Code diff details:
  - `tests/parser/engine/test_inkling.py` modified +46/-5 (51 lines); hunks: -166,9 +166,13 @@ def _delegating(mock_tokenizer, tools=None):; -186,7 +190,14 @@ def _stream_delegating(parser, request, text, chunk_size, p...; symbols: _delegating, _stream_delegating, TestArgConverter, test_plain_text_non_streaming
  - `vllm/parser/inkling.py` modified +11/-6 (17 lines); hunks: -189,9 +189,14 @@ def inkling_config() -> ParserEngineConfig:; -204,11 +209,11 @@ def inkling_config() -> ParserEngineConfig:; symbols: inkling_config
- Key code excerpts:

```diff
diff -- tests/parser/engine/test_inkling.py
@@ -166,9 +166,13 @@ def _delegating(mock_tokenizer, tools=None):
-    tokens per delta; return ``(content, reasoning, ordered tool names)``."""
+    tokens per delta; return ``(content, reasoning, ordered tool names,
+    ordered tool arguments)``. Arguments arrive in fragments, so they are
+    concatenated per tool index."""
-    content, reasoning, tools = "", "", {}
+    content, reasoning = "", ""
diff -- vllm/parser/inkling.py
@@ -189,9 +189,14 @@ def inkling_config() -> ParserEngineConfig:
+        # Opening a block that renders as visible content proves no reasoning
+        # is still open. Confirming that here is what lets DelegatingParser
+        # hand the following blocks to the tool pass: the reasoning pass only
+        # leaves its reasoning phase on an explicit reasoning-end event, and a
+        # response with no thinking block never emits one otherwise.
-            (),
```

- Extracted files (not manually reviewed):
  - tests: `tests/parser/engine/test_inkling.py` modified +46/-5
  - runtime: `vllm/parser/inkling.py` modified +11/-6
- Risk and verification: The diff ships test coverage in `tests/parser/engine/test_inkling.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #51391 - [Bugfix][Parser] Prevent Inkling block-end leakage with tools

- Link: https://github.com/vllm-project/vllm/pull/51391
- Status/date: merged / 2026-08-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/parser/engine/test_inkling.py`; associated commits `75231eff2f38`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +352/-30, 431 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/parser/engine/test_inkling.py` modified +212/-0 (212 lines); hunks: -19,6 +19,10; -140,6 +144,51 @@ def _collect_reasoning(results) -> str:; symbols: _collect_reasoning, _function_tool, _delegating, _stream_delegating, touching `_collect_reasoning, _function_tool, _delegating`; `vllm/parser/engine/streaming_parser_engine.py` modified +55/-30 (85 lines); hunks: -156,6 +156,13 @@ def __init__(; -186,6 +193,7 @@ def reset(self, initial_state: ParserState | None = None) ->...; symbols: __init__, reset, feed, _on_terminal, touching `__init__, reset, feed`.
- Code diff details:
  - `tests/parser/engine/test_inkling.py` modified +212/-0 (212 lines); hunks: -19,6 +19,10; -140,6 +144,51 @@ def _collect_reasoning(results) -> str:; symbols: _collect_reasoning, _function_tool, _delegating, _stream_delegating
  - `vllm/parser/engine/streaming_parser_engine.py` modified +55/-30 (85 lines); hunks: -156,6 +156,13 @@ def __init__(; -186,6 +193,7 @@ def reset(self, initial_state: ParserState | None = None) ->...; symbols: __init__, reset, feed, _on_terminal
- Key code excerpts:

```diff
diff -- tests/parser/engine/test_inkling.py
@@ -19,6 +19,10 @@
+from vllm.entrypoints.openai.chat_completion.protocol import (
+    ChatCompletionToolsParam,
+    FunctionDefinition,
+)
@@ -140,6 +144,51 @@ def _collect_reasoning(results) -> str:
+def _function_tool(name: str = "get_weather") -> ChatCompletionToolsParam:
diff -- vllm/parser/engine/streaming_parser_engine.py
@@ -156,6 +156,13 @@ def __init__(
+        # TOOL_CALL_END may close an inner call rather than its lexical wrapper,
+        # as in MiniMax, so identify exits from state transitions instead.
+        self._tool_exit_terminals: frozenset[str] = frozenset(
+            terminal
+            for (state, terminal), tr in config.transitions.items()
+            if state in self._TOOL_STATES and tr.next_state not in self._TOOL_STATES
```

- Extracted files (not manually reviewed):
  - tests: `tests/parser/engine/test_inkling.py` modified +212/-0
  - runtime: `vllm/parser/engine/streaming_parser_engine.py` modified +55/-30
- Risk and verification: The diff ships test coverage in `tests/parser/engine/test_inkling.py`, `tests/parser/engine/test_parser_engine.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #50528 - [Bugfix][Parser] Emit REASONING_END for Inkling tool calls that follow no thinking block

- Link: https://github.com/vllm-project/vllm/pull/50528
- Status/date: merged / 2026-08-10
- Trace source: `git log --name-only -- <model-files>` found it through `tests/parser/engine/test_inkling.py`, `vllm/parser/inkling.py`; associated commits `0820125ae99f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +160/-12, 219 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/parser/engine/test_inkling.py` modified +84/-1 (85 lines); hunks: -23,8 +23,10; -786,3 +788,84 @@ def test_visible_text_then_tool_streaming(; symbols: test_visible_text_then_tool_streaming, test_tool_start_from_message_header_streaming, test_function_name_header_before_tool_start_streaming, test_content_state_tool_start_streaming, touching `test_visible_text_then_tool_streaming, test_tool_start_from_message_header_streaming, test_function_name_header_before_tool_start_streaming`; `vllm/parser/inkling.py` modified +4/-2 (6 lines); hunks: -202,9 +202,11 @@ def inkling_config() -> ParserEngineConfig:; -231,7 +233,7 @@ def inkling_config() -> ParserEngineConfig:; symbols: inkling_config, touching `inkling_config`.
- Code diff details:
  - `tests/parser/engine/test_inkling.py` modified +84/-1 (85 lines); hunks: -23,8 +23,10; -786,3 +788,84 @@ def test_visible_text_then_tool_streaming(; symbols: test_visible_text_then_tool_streaming, test_tool_start_from_message_header_streaming, test_function_name_header_before_tool_start_streaming, test_content_state_tool_start_streaming
  - `vllm/parser/inkling.py` modified +4/-2 (6 lines); hunks: -202,9 +202,11 @@ def inkling_config() -> ParserEngineConfig:; -231,7 +233,7 @@ def inkling_config() -> ParserEngineConfig:; symbols: inkling_config
- Key code excerpts:

```diff
diff -- tests/parser/engine/test_inkling.py
@@ -23,8 +23,10 @@
+from vllm.parser.engine.events import EventType
-from vllm.parser.inkling import InklingParser, _inkling_arg_converter
+from vllm.parser.engine.streaming_parser_engine import StreamingParserEngine
+from vllm.parser.inkling import InklingParser, _inkling_arg_converter, inkling_config
@@ -786,3 +788,84 @@ def test_visible_text_then_tool_streaming(
+    @pytest.mark.parametrize("chunk_size", [1, 3, 7, 64])
diff -- vllm/parser/inkling.py
@@ -202,9 +202,11 @@ def inkling_config() -> ParserEngineConfig:
+        # A tool block confirms the same boundary, and is the one opener that
+        # can start a turn with no visible block ahead of it.
-            (EventType.TOOL_CALL_START,),
+            (EventType.REASONING_END, EventType.TOOL_CALL_START),
@@ -231,7 +233,7 @@ def inkling_config() -> ParserEngineConfig:
-            (EventType.TOOL_CALL_START,),
```

- Extracted files (not manually reviewed):
  - tests: `tests/parser/engine/test_inkling.py` modified +84/-1
  - runtime: `vllm/parser/inkling.py` modified +4/-2
- Risk and verification: The diff ships test coverage in `tests/parser/engine/test_engine.py`, `tests/parser/engine/test_inkling.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #49315 - [2/N][Feat][Perf] Add new warmup infrastructure for JITs. Add predicate filtering for JIT warmup, and migrate Inkling FA4

- Link: https://github.com/vllm-project/vllm/pull/49315
- Status/date: merged / 2026-08-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/inkling/test_fa4_rel_attention.py`, `tests/models/inkling/test_fa4_warmup.py`, `vllm/models/inkling/nvidia/attention.py`, `vllm/models/inkling/nvidia/ops/__init__.py`, `vllm/models/inkling/nvidia/ops/fa4_rel_attention.py`; associated commits `6c95a641e95c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +743/-390, 1498 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling/nvidia/ops/fa4_rel_attention.py` modified +333/-67 (400 lines); hunks: -3,12 +3,23; -98,73 +109,328 @@ def inkling_fa4_num_splits(; symbols: bucket_max_seqlen_q, inkling_fa4_num_splits, inkling_fa4_rel_attention, _num_warps_bucket, touching `bucket_max_seqlen_q, inkling_fa4_num_splits, inkling_fa4_rel_attention`; `tests/models/inkling/test_fa4_warmup.py` modified +84/-29 (113 lines); hunks: -1,17 +1,47; -28,8 +58,13 @@ def test_bucket_max_seqlen_q():; symbols: _vllm_config_from_reference_config, test_bucket_max_seqlen_q, test_warmup_enumerates_every_runtime_compile_class, touching `_vllm_config_from_reference_config, test_bucket_max_seqlen_q, test_warmup_enumerates_every_runtime_compile_class`; `vllm/models/inkling/nvidia/attention.py` modified +2/-22 (24 lines); hunks: -35,11 +35,10; -175,25 +174,6 @@ def __init__(; symbols: __init__, get_attn_backend, _attention, touching `__init__, get_attn_backend, _attention`; `tests/models/inkling/test_fa4_rel_attention.py` modified +4/-4 (8 lines); hunks: -2,8 +2,8; -23,9 +23,9; symbols: _run_case, touching `_run_case`.
- Code diff details:
  - `vllm/models/inkling/nvidia/ops/fa4_rel_attention.py` modified +333/-67 (400 lines); hunks: -3,12 +3,23; -98,73 +109,328 @@ def inkling_fa4_num_splits(; symbols: bucket_max_seqlen_q, inkling_fa4_num_splits, inkling_fa4_rel_attention, _num_warps_bucket
  - `tests/models/inkling/test_fa4_warmup.py` modified +84/-29 (113 lines); hunks: -1,17 +1,47; -28,8 +58,13 @@ def test_bucket_max_seqlen_q():; symbols: _vllm_config_from_reference_config, test_bucket_max_seqlen_q, test_warmup_enumerates_every_runtime_compile_class
  - `vllm/models/inkling/nvidia/attention.py` modified +2/-22 (24 lines); hunks: -35,11 +35,10; -175,25 +174,6 @@ def __init__(; symbols: __init__, get_attn_backend, _attention
  - `tests/models/inkling/test_fa4_rel_attention.py` modified +4/-4 (8 lines); hunks: -2,8 +2,8; -23,9 +23,9; symbols: _run_case
  - `vllm/models/inkling/nvidia/ops/__init__.py` modified +4/-2 (6 lines); hunks: -15,11 +15,13
- Key code excerpts:

```diff
diff -- vllm/models/inkling/nvidia/ops/fa4_rel_attention.py
@@ -3,12 +3,23 @@
+from dataclasses import dataclass
-from typing import Any
+from typing import TYPE_CHECKING, Any
+from vllm.distributed import get_tensor_model_parallel_world_size
+from vllm.model_executor.warmup.jit_warmup import (
+    VllmJitKernel,
diff -- tests/models/inkling/test_fa4_warmup.py
@@ -1,17 +1,47 @@
+from types import SimpleNamespace
+import vllm.models.inkling.nvidia.ops.fa4_rel_attention as fa4_rel_attention
+from vllm.models.inkling.configs import InklingMMConfig, InklingModelConfig
+    InklingFA4RelAttentionKernel,
+    _num_warps_bucket,
-from vllm.models.inkling.nvidia.ops.fa4_warmup import (
diff -- vllm/models/inkling/nvidia/attention.py
@@ -35,11 +35,10 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling/nvidia/ops/fa4_rel_attention.py` modified +333/-67; `vllm/models/inkling/nvidia/attention.py` modified +2/-22; `vllm/models/inkling/nvidia/ops/__init__.py` modified +4/-2
  - tests: `tests/models/inkling/test_fa4_warmup.py` modified +84/-29; `tests/models/inkling/test_fa4_rel_attention.py` modified +4/-4
- Risk and verification: The diff ships test coverage in `tests/model_executor/test_jit_warmup.py`, `tests/models/inkling/test_fa4_rel_attention.py`, `tests/models/inkling/test_fa4_warmup.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #51850 - [Bugfix] Support HF-config compat for Inkling

- Link: https://github.com/vllm-project/vllm/pull/51850
- Status/date: merged / 2026-08-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/inkling/configs.py`; associated commits `ded6c452c365`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +19/-1, 43 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling/configs.py` modified +19/-1 (20 lines); hunks: -22,6 +22,7 @@ def __init__(; -41,7 +42,8 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/models/inkling/configs.py` modified +19/-1 (20 lines); hunks: -22,6 +22,7 @@ def __init__(; -41,7 +42,8 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/models/inkling/configs.py
@@ -22,6 +22,7 @@ def __init__(
+        moe_intermediate_size: int | None = None,
@@ -41,7 +42,8 @@ def __init__(
-        sconv_kernel_size: int = 4,
+        sconv_kernel_size: int | None = None,
+        conv_kernel_size: int | None = None,
@@ -77,8 +79,24 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling/configs.py` modified +19/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/inkling/configs.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #58792 - [Bugfix][Frontend] Fix Inkling tool name leaking into content after reasoning

- Link: https://github.com/vllm-project/vllm/pull/58792
- Status/date: merged / 2026-09-26
- Trace source: `git log --name-only -- <model-files>` found it through `tests/parser/engine/test_inkling.py`, `vllm/parser/inkling.py`; associated commits `fdcce47e9bd9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +38/-3, 81 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/parser/engine/test_inkling.py` modified +34/-0 (34 lines); hunks: -23,8 +23,13; -166,6 +171,11 @@ def _delegating(mock_tokenizer, tools=None):; symbols: _delegating, _TwoPassInklingParser, _stream_delegating, test_reasoning_then_tool_streaming, touching `_delegating, _TwoPassInklingParser, _stream_delegating`; `vllm/parser/inkling.py` modified +4/-3 (7 lines); hunks: -167,19 +167,20 @@ def inkling_config() -> ParserEngineConfig:; symbols: inkling_config, touching `inkling_config`.
- Code diff details:
  - `tests/parser/engine/test_inkling.py` modified +34/-0 (34 lines); hunks: -23,8 +23,13; -166,6 +171,11 @@ def _delegating(mock_tokenizer, tools=None):; symbols: _delegating, _TwoPassInklingParser, _stream_delegating, test_reasoning_then_tool_streaming
  - `vllm/parser/inkling.py` modified +4/-3 (7 lines); hunks: -167,19 +167,20 @@ def inkling_config() -> ParserEngineConfig:; symbols: inkling_config
- Key code excerpts:

```diff
diff -- tests/parser/engine/test_inkling.py
@@ -23,8 +23,13 @@
+from vllm.parser.abstract_parser import DelegatingParser
+from vllm.parser.engine.registered_adapters import (
+    InklingParserReasoningAdapter,
+    InklingParserToolAdapter,
+)
@@ -166,6 +171,11 @@ def _delegating(mock_tokenizer, tools=None):
diff -- vllm/parser/inkling.py
@@ -167,19 +167,20 @@ def inkling_config() -> ParserEngineConfig:
-    # Block-end terminals behave identically regardless of label. A
-    # closed tool block returns to CONTENT (Inkling has no section wrapper;
+    # A closed tool block returns to CONTENT (Inkling has no section wrapper;
+    # In a reasoning block, THINK_END defers REASONING_END to the next block
+    # opener so the function-name header is not emitted as content.
-            (EventType.REASONING_END,),
```

- Extracted files (not manually reviewed):
  - tests: `tests/parser/engine/test_inkling.py` modified +34/-0
  - runtime: `vllm/parser/inkling.py` modified +4/-3
- Risk and verification: The diff ships test coverage in `tests/parser/engine/test_inkling.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #61921 - [Bugfix][Model] Honor quantization config in Inkling MTP

- Link: https://github.com/vllm-project/vllm/pull/61921
- Status/date: merged / 2026-10-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/inkling/amd/mtp.py`, `vllm/models/inkling/nvidia/mtp.py`; associated commits `76081b9ee4bf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +58/-18, 212 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling/amd/mtp.py` modified +29/-9 (38 lines); hunks: -4,7 +4,7; -28,18 +28,23; symbols: _select_mtp_depth_count, InklingMTPDepthLayer, __init__, touching `_select_mtp_depth_count, InklingMTPDepthLayer, __init__`; `vllm/models/inkling/nvidia/mtp.py` modified +29/-9 (38 lines); hunks: -4,7 +4,7; -28,18 +28,23; symbols: _select_mtp_depth_count, InklingMTPDepthLayer, __init__, touching `_select_mtp_depth_count, InklingMTPDepthLayer, __init__`.
- Code diff details:
  - `vllm/models/inkling/amd/mtp.py` modified +29/-9 (38 lines); hunks: -4,7 +4,7; -28,18 +28,23; symbols: _select_mtp_depth_count, InklingMTPDepthLayer, __init__
  - `vllm/models/inkling/nvidia/mtp.py` modified +29/-9 (38 lines); hunks: -4,7 +4,7; -28,18 +28,23; symbols: _select_mtp_depth_count, InklingMTPDepthLayer, __init__
- Key code excerpts:

```diff
diff -- vllm/models/inkling/amd/mtp.py
@@ -4,7 +4,7 @@
-(``2H -> H``) and a full Inkling transformer block (dense bf16 MLP, with the
+(``2H -> H``) and a full Inkling transformer block (dense MLP, with the
@@ -28,18 +28,23 @@
+from vllm.model_executor.layers.quantization import QuantizationConfig
-from vllm.model_executor.models.utils import maybe_prefix
+from vllm.model_executor.models.utils import WeightsMapper, maybe_prefix
diff -- vllm/models/inkling/nvidia/mtp.py
@@ -4,7 +4,7 @@
-(``2H -> H``) and a full Inkling transformer block (dense bf16 MLP, with the
+(``2H -> H``) and a full Inkling transformer block (dense MLP, with the
@@ -28,18 +28,23 @@
+from vllm.model_executor.layers.quantization import QuantizationConfig
-from vllm.model_executor.models.utils import maybe_prefix
+from vllm.model_executor.models.utils import WeightsMapper, maybe_prefix
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling/amd/mtp.py` modified +29/-9; `vllm/models/inkling/nvidia/mtp.py` modified +29/-9
- Risk and verification: Runtime changes concentrate in `vllm/models/inkling/amd/mtp.py`, `vllm/models/inkling/nvidia/mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #61883 - [Chore] Use upstream Transformers InklingProcessor

- Link: https://github.com/vllm-project/vllm/pull/61883
- Status/date: merged / 2026-10-17
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/inkling/common/mm_preprocess.py`; associated commits `f8112704d54a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +61/-569, 706 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling/common/mm_preprocess.py` modified +61/-59 (120 lines); hunks: -4,12 +4,15; -29,18 +32,19; symbols: _parse_audio_data, _rescale_image, inkling_vision_enabled, get_hf_config, touching `_parse_audio_data, _rescale_image, inkling_vision_enabled`.
- Code diff details:
  - `vllm/models/inkling/common/mm_preprocess.py` modified +61/-59 (120 lines); hunks: -4,12 +4,15; -29,18 +32,19; symbols: _parse_audio_data, _rescale_image, inkling_vision_enabled, get_hf_config
- Key code excerpts:

```diff
diff -- vllm/models/inkling/common/mm_preprocess.py
@@ -4,12 +4,15 @@
+import math
+from PIL import Image
+from transformers import InklingProcessor
@@ -29,18 +32,19 @@
-from vllm.transformers_utils.processors.inkling import (
-    AUDIO_MARKER_ID,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling/common/mm_preprocess.py` modified +61/-59
- Risk and verification: Runtime changes concentrate in `vllm/models/inkling/common/mm_preprocess.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #51951 - [Bugfix][Model] Fix Inkling NVIDIA sconv cache block-size mismatch

- Link: https://github.com/vllm-project/vllm/pull/51951
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/inkling/test_qkvr_prep.py`, `vllm/models/inkling/nvidia/attention.py`, `vllm/models/inkling/nvidia/model.py`, `vllm/models/inkling/nvidia/sconv_swa_attn.py`, `vllm/models/inkling/nvidia/short_conv.py`; associated commits `21ef2e5b0a49`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +146/-8, 212 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/inkling/test_qkvr_prep.py` modified +126/-2 (128 lines); hunks: -1,17 +1,29; -256,6 +268,118 @@ def test_fused_sconv_negative_slots_skip_cache_writes():; symbols: test_fused_sconv_negative_slots_skip_cache_writes, test_short_conv_indexes_planner_enlarged_conv_blocks, touching `test_fused_sconv_negative_slots_skip_cache_writes, test_short_conv_indexes_planner_enlarged_conv_blocks`; `vllm/models/inkling/nvidia/sconv_swa_attn.py` modified +11/-3 (14 lines); hunks: -150,9 +150,10 @@ def __init__(; -179,6 +180,13 @@ def __init__(; symbols: __init__, forward, cache_block_size, get_attn_backend, touching `__init__, forward, cache_block_size`; `vllm/models/inkling/nvidia/short_conv.py` modified +7/-1 (8 lines); hunks: -72,7 +72,13 @@ def forward(self, x: torch.Tensor, positions: torch.Tensor) -...; symbols: forward, touching `forward`; `vllm/models/inkling/nvidia/attention.py` modified +1/-1 (2 lines); hunks: -260,7 +260,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `tests/models/inkling/test_qkvr_prep.py` modified +126/-2 (128 lines); hunks: -1,17 +1,29; -256,6 +268,118 @@ def test_fused_sconv_negative_slots_skip_cache_writes():; symbols: test_fused_sconv_negative_slots_skip_cache_writes, test_short_conv_indexes_planner_enlarged_conv_blocks
  - `vllm/models/inkling/nvidia/sconv_swa_attn.py` modified +11/-3 (14 lines); hunks: -150,9 +150,10 @@ def __init__(; -179,6 +180,13 @@ def __init__(; symbols: __init__, forward, cache_block_size, get_attn_backend
  - `vllm/models/inkling/nvidia/short_conv.py` modified +7/-1 (8 lines); hunks: -72,7 +72,13 @@ def forward(self, x: torch.Tensor, positions: torch.Tensor) -...; symbols: forward
  - `vllm/models/inkling/nvidia/attention.py` modified +1/-1 (2 lines); hunks: -260,7 +260,7 @@ def forward(; symbols: forward
  - `vllm/models/inkling/nvidia/model.py` modified +1/-1 (2 lines); hunks: -108,7 +108,7 @@ def _sconv_add_norm(; symbols: _sconv_add_norm
- Key code excerpts:

```diff
diff -- tests/models/inkling/test_qkvr_prep.py
@@ -1,17 +1,29 @@
+from types import SimpleNamespace
+from torch import nn
+from vllm.models.inkling.amd import sconv_swa_attn as amd_sconv_swa_attn
+from vllm.models.inkling.amd import short_conv as amd_short_conv
+from vllm.models.inkling.nvidia import sconv_swa_attn as nvidia_sconv_swa_attn
+from vllm.models.inkling.nvidia import short_conv as nvidia_short_conv
diff -- vllm/models/inkling/nvidia/sconv_swa_attn.py
@@ -150,9 +150,10 @@ def __init__(
-        # padded to a power of two so every layer's conv page is the same size
-        # and an exact multiple of the attention page (the page unifier then
-        # scales attention block sizes instead of padding).
+        # padded to a power of two so every layer's conv page is the same size.
+        # The page unifier may still scale the logical conv block size up to
+        # match a larger attention page; index the bound cache with its runtime
diff -- vllm/models/inkling/nvidia/short_conv.py
@@ -72,7 +72,13 @@ def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/inkling/test_qkvr_prep.py` modified +126/-2
  - runtime: `vllm/models/inkling/nvidia/sconv_swa_attn.py` modified +11/-3; `vllm/models/inkling/nvidia/short_conv.py` modified +7/-1; `vllm/models/inkling/nvidia/attention.py` modified +1/-1; `vllm/models/inkling/nvidia/model.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `tests/models/inkling/test_qkvr_prep.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #66891 - [Bugfix][Frontend] Render tool-result media in the Inkling renderer

- Link: https://github.com/vllm-project/vllm/pull/66891
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `tests/renderers/test_inkling.py`, `vllm/renderers/inkling_encoding.py`; associated commits `ddb0cb8cb835`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +147/-10, 172 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/renderers/test_inkling.py` modified +102/-0 (102 lines); hunks: -261,6 +261,108 @@ def test_tool_response_name_from_message(self, inkling_tok...; symbols: test_tool_response_name_from_message, test_tool_response_image_part, test_tool_response_image_marker_per_part, test_tool_response_multiple_text_parts, touching `test_tool_response_name_from_message, test_tool_response_image_part, test_tool_response_image_marker_per_part`; `vllm/renderers/inkling_encoding.py` modified +45/-10 (55 lines); hunks: -132,17 +132,52 @@ def render_inkling_messages(; symbols: render_inkling_messages, touching `render_inkling_messages`.
- Code diff details:
  - `tests/renderers/test_inkling.py` modified +102/-0 (102 lines); hunks: -261,6 +261,108 @@ def test_tool_response_name_from_message(self, inkling_tok...; symbols: test_tool_response_name_from_message, test_tool_response_image_part, test_tool_response_image_marker_per_part, test_tool_response_multiple_text_parts
  - `vllm/renderers/inkling_encoding.py` modified +45/-10 (55 lines); hunks: -132,17 +132,52 @@ def render_inkling_messages(; symbols: render_inkling_messages
- Key code excerpts:

```diff
diff -- tests/renderers/test_inkling.py
@@ -261,6 +261,108 @@ def test_tool_response_name_from_message(self, inkling_tokenizer):
+    def test_tool_response_image_part(self, inkling_tokenizer):
+        """Tool results may carry images (e.g. screenshots); every part must
+        render and the image must emit a marker for the MM processor."""
+        messages = [
+            {
+                "role": "tool",
diff -- vllm/renderers/inkling_encoding.py
@@ -132,17 +132,52 @@ def render_inkling_messages(
-            tool_name = message.get("name") or tool_call_id_to_name.get(
-                str(message.get("tool_call_id") or ""), ""
-            )
-            _append_message(
-                input_ids,
-                tokenizer,
```

- Extracted files (not manually reviewed):
  - tests: `tests/renderers/test_inkling.py` modified +102/-0
  - runtime: `vllm/renderers/inkling_encoding.py` modified +45/-10
- Risk and verification: The selected diff files include tests in `tests/renderers/test_inkling.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #67319 - [Recipe] Add Inkling 2 Small

- Link: https://github.com/vllm-project/vllm/pull/67319
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/thinkingmachines/Inkling-2-Small.yaml`; associated commits `b9fdd3f7536c`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +180/-0, 181 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/thinkingmachines/Inkling-2-Small.yaml` added +180/-0 (180 lines); hunks: -0,0 +1,180.
- Code diff details:
  - `recipes/models/thinkingmachines/Inkling-2-Small.yaml` added +180/-0 (180 lines); hunks: -0,0 +1,180
- Key code excerpts:

```diff
diff -- recipes/models/thinkingmachines/Inkling-2-Small.yaml
@@ -0,0 +1,180 @@
+# yaml-language-server: $schema=https://recipes.vllm.ai/recipe.schema.json
+meta:
+  title: "Inkling 2 Small"
+  slug: "inkling-2-small"
+  provider: "Thinking Machines Lab"
+  description: "Multimodal (text and image in, text out) MoE from Thinking Machines Lab with 594B total and 17B active parameters, up to 1M context, attention residuals, relative-
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/thinkingmachines/Inkling-2-Small.yaml` added +180/-0
- Risk and verification: The matched documentation or recipe is in `recipes/models/thinkingmachines/Inkling-2-Small.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #67322 - [Recipe] Use the inkling-2-small image for Inkling 2 Small

- Link: https://github.com/vllm-project/vllm/pull/67322
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/thinkingmachines/Inkling-2-Small.yaml`; associated commits `6363872519d4`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +7/-1, 24 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/thinkingmachines/Inkling-2-Small.yaml` modified +7/-1 (8 lines); hunks: -20,9 +20,11 @@ model:; -121,6 +123,10 @@ guide: |.
- Code diff details:
  - `recipes/models/thinkingmachines/Inkling-2-Small.yaml` modified +7/-1 (8 lines); hunks: -20,9 +20,11 @@ model:; -121,6 +123,10 @@ guide: |
- Key code excerpts:

```diff
diff -- recipes/models/thinkingmachines/Inkling-2-Small.yaml
@@ -20,9 +20,11 @@ model:
+  docker_image: "vllm/vllm-openai:inkling-2-small"
-    pip:
+      note: "Serve from the `vllm/vllm-openai:inkling-2-small` image; no pip wheel is available yet."
+    pip: false
@@ -121,6 +123,10 @@ guide: |
+  ## Runtime
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/thinkingmachines/Inkling-2-Small.yaml` modified +7/-1
- Risk and verification: The matched documentation or recipe is in `recipes/models/thinkingmachines/Inkling-2-Small.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #67398 - [Rust Frontend] Render tool-result media in the Inkling renderer

- Link: https://github.com/vllm-project/vllm/pull/67398
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/chat/src/renderer/inkling/fixtures/tool_media_input.json`, `rust/src/chat/src/renderer/inkling/fixtures/tool_media_output.txt`, `rust/src/chat/src/renderer/inkling/mod.rs`, `rust/src/chat/src/renderer/inkling/tests.rs`; associated commits `42a565983a03`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 4 files, +240/-25, 320 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/chat/src/renderer/inkling/fixtures/tool_media_input.json` added +140/-0 (140 lines); hunks: -0,0 +1,140; `rust/src/chat/src/renderer/inkling/mod.rs` modified +73/-24 (97 lines); hunks: -131,21 +131,33 @@ impl InklingChatRenderer {; -212,30 +224,41 @@ impl InklingChatRenderer {; `rust/src/chat/src/renderer/inkling/tests.rs` modified +26/-1 (27 lines); hunks: -18,7 +18,7 @@ use super::{; -196,6 +196,31 @@ fn renders_reasoning_text_tool_call_and_tool_response() {; `rust/src/chat/src/renderer/inkling/fixtures/tool_media_output.txt` added +1/-0 (1 lines); hunks: -0,0 +1.
- Code diff details:
  - `rust/src/chat/src/renderer/inkling/fixtures/tool_media_input.json` added +140/-0 (140 lines); hunks: -0,0 +1,140
  - `rust/src/chat/src/renderer/inkling/mod.rs` modified +73/-24 (97 lines); hunks: -131,21 +131,33 @@ impl InklingChatRenderer {; -212,30 +224,41 @@ impl InklingChatRenderer {
  - `rust/src/chat/src/renderer/inkling/tests.rs` modified +26/-1 (27 lines); hunks: -18,7 +18,7 @@ use super::{; -196,6 +196,31 @@ fn renders_reasoning_text_tool_call_and_tool_response() {
  - `rust/src/chat/src/renderer/inkling/fixtures/tool_media_output.txt` added +1/-0 (1 lines); hunks: -0,0 +1
- Key code excerpts:

```diff
diff -- rust/src/chat/src/renderer/inkling/fixtures/tool_media_input.json
@@ -0,0 +1,140 @@
+{
+  "add_generation_prompt": false,
+  "messages": [
+    {
+      "role": "assistant",
+      "content": "",
diff -- rust/src/chat/src/renderer/inkling/mod.rs
@@ -131,21 +131,33 @@ impl InklingChatRenderer {
-    fn write_image_block(&self, out: &mut Vec<u32>, role_token_id: u32) {
-        out.push(role_token_id);
+    fn write_image_block(
+        &self,
+        out: &mut Vec<u32>,
+        role_token_id: u32,
diff -- rust/src/chat/src/renderer/inkling/tests.rs
@@ -18,7 +18,7 @@ use super::{
```

- Extracted files (not manually reviewed):
  - other: `rust/src/chat/src/renderer/inkling/fixtures/tool_media_input.json` added +140/-0; `rust/src/chat/src/renderer/inkling/mod.rs` modified +73/-24; `rust/src/chat/src/renderer/inkling/tests.rs` modified +26/-1; `rust/src/chat/src/renderer/inkling/fixtures/tool_media_output.txt` added +1/-0
- Risk and verification: No explicit test appears among the selected files; future edits should add or run model loading, short generation, and parser/multimodal regression checks.

### PR #67325 - [Model] Add Inkling 2 Small

- Link: https://github.com/vllm-project/vllm/pull/67325
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/chat/src/multimodal/models/inkling2.rs`, `rust/src/chat/src/multimodal/models/inkling2/tests.rs`, `rust/src/chat/src/renderer/inkling/inkling2.rs`, `rust/src/chat/src/renderer/inkling/inkling2/tests.rs`, `rust/src/chat/src/renderer/inkling/mod.rs` and 54 files; associated commits `abb8194dc35e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 88 files, +17440/-72, 18336 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling2/nvidia/ops/attention.py` added +1315/-0 (1315 lines); hunks: -0,0 +1,1315; symbols: plan_attention, Inkling2FA4RelAttentionKernel, CompileKey, kernel, touching `plan_attention, Inkling2FA4RelAttentionKernel, CompileKey`; `vllm/models/inkling2/nvidia/ops/moe.py` added +1146/-0 (1146 lines); hunks: -0,0 +1,1146; symbols: _sum8, _selection_keys, _key_values, _log_sigmoid, touching `_sum8, _selection_keys, _key_values`; `vllm/models/inkling2/nvidia/ops/sconv.py` added +894/-0 (894 lines); hunks: -0,0 +1,894; symbols: _cached_taps, _cached_tap, _tap_sum, _conv, touching `_cached_taps, _cached_tap, _tap_sum`; `vllm/models/inkling2/nvidia/model.py` added +748/-0 (748 lines); hunks: -0,0 +1,748; symbols: Inkling2RMSNorm, __init__, _load, forward, touching `Inkling2RMSNorm, __init__, _load`.
- Code diff details:
  - `vllm/models/inkling2/nvidia/ops/attention.py` added +1315/-0 (1315 lines); hunks: -0,0 +1,1315; symbols: plan_attention, Inkling2FA4RelAttentionKernel, CompileKey, kernel
  - `vllm/models/inkling2/nvidia/ops/moe.py` added +1146/-0 (1146 lines); hunks: -0,0 +1,1146; symbols: _sum8, _selection_keys, _key_values, _log_sigmoid
  - `vllm/models/inkling2/nvidia/ops/sconv.py` added +894/-0 (894 lines); hunks: -0,0 +1,894; symbols: _cached_taps, _cached_tap, _tap_sum, _conv
  - `vllm/models/inkling2/nvidia/model.py` added +748/-0 (748 lines); hunks: -0,0 +1,748; symbols: Inkling2RMSNorm, __init__, _load, forward
  - `tests/models/inkling2/test_moe.py` added +601/-0 (601 lines); hunks: -0,0 +1,601; symbols: dequant_nvfp4, dequant_mxfp8, unswizzle_block_scales, unshuffle_rows
- Key code excerpts:

```diff
diff -- vllm/models/inkling2/nvidia/ops/attention.py
@@ -0,0 +1,1315 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Inkling2 attention kernels: FA4 relative attention, gate/sink, log-scaling."""
+from dataclasses import dataclass
+from functools import partial
+from typing import Any
diff -- vllm/models/inkling2/nvidia/ops/moe.py
@@ -0,0 +1,1146 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Inkling2 MoE kernels: top-k gate, the tile-padded expert row layout of the
+expert GEMMs (`trtllm_bmm`) with the activations quantized into it, and the
+top-k combine.
+"""
diff -- vllm/models/inkling2/nvidia/ops/sconv.py
@@ -0,0 +1,894 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling2/nvidia/ops/attention.py` added +1315/-0; `vllm/models/inkling2/nvidia/ops/moe.py` added +1146/-0; `vllm/models/inkling2/nvidia/ops/sconv.py` added +894/-0; `vllm/models/inkling2/nvidia/model.py` added +748/-0; `vllm/models/inkling2/nvidia/dspark.py` added +589/-0; `vllm/models/inkling2/nvidia/attention.py` added +525/-0
  - tests: `tests/models/inkling2/test_moe.py` added +601/-0; `tests/models/inkling2/test_core_ops.py` added +443/-0
- Risk and verification: The selected diff files include tests in `tests/models/inkling2/test_moe.py`, `tests/models/inkling2/test_core_ops.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #67880 - [Model] Inkling 2: Hopper (SM90) support

- Link: https://github.com/vllm-project/vllm/pull/67880
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/inkling2/test_attention.py`, `tests/models/inkling2/test_dspark.py`, `tests/models/inkling2/test_model.py`, `tests/models/inkling2/test_moe.py`, `tests/models/inkling2/test_vision.py` and 17 files; associated commits `5201ec057449`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +853/-97, 1312 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling2/nvidia/ops/attention_sm90.py` added +311/-0 (311 lines); hunks: -0,0 +1,311; symbols: _sigmoid, _rel_attention_kernel, _block_m, rel_attention, touching `_sigmoid, _rel_attention_kernel, _block_m`; `vllm/models/inkling2/nvidia/ops/moe_sm90.py` added +195/-0 (195 lines); hunks: -0,0 +1,195; symbols: _dequant_e2m1, _dequant_e4m3, _expand_scales, _expert_gemm_kernel, touching `_dequant_e2m1, _dequant_e4m3, _expand_scales`; `vllm/models/inkling2/nvidia/ops/attention.py` modified +95/-29 (124 lines); hunks: -20,6 +20,9; -1219,7 +1222,6 @@ def _decode_attention(; symbols: _decode_attention, _launch_rel_verify, touching `_decode_attention, _launch_rel_verify`; `tests/models/inkling2/test_attention.py` modified +48/-22 (70 lines); hunks: -15,9 +15,9; -93,7 +93,7 @@ def _ref_attention(; symbols: _ref_attention, test_inkling2_rel_attention, test_inkling2_rel_decode_attention, touching `_ref_attention, test_inkling2_rel_attention, test_inkling2_rel_decode_attention`.
- Code diff details:
  - `vllm/models/inkling2/nvidia/ops/attention_sm90.py` added +311/-0 (311 lines); hunks: -0,0 +1,311; symbols: _sigmoid, _rel_attention_kernel, _block_m, rel_attention
  - `vllm/models/inkling2/nvidia/ops/moe_sm90.py` added +195/-0 (195 lines); hunks: -0,0 +1,195; symbols: _dequant_e2m1, _dequant_e4m3, _expand_scales, _expert_gemm_kernel
  - `vllm/models/inkling2/nvidia/ops/attention.py` modified +95/-29 (124 lines); hunks: -20,6 +20,9; -1219,7 +1222,6 @@ def _decode_attention(; symbols: _decode_attention, _launch_rel_verify
  - `tests/models/inkling2/test_attention.py` modified +48/-22 (70 lines); hunks: -15,9 +15,9; -93,7 +93,7 @@ def _ref_attention(; symbols: _ref_attention, test_inkling2_rel_attention, test_inkling2_rel_decode_attention
  - `vllm/models/inkling2/nvidia/ops/nvfp4.py` modified +50/-0 (50 lines); hunks: -13,14 +13,60; -84,6 +130,10 @@ def _quantize_block(x, encoder_scale, decoder_scale, outer_s...; symbols: _e2m1, _pack_roundtrip, _quantize_block, _e2m1_pair
- Key code excerpts:

```diff
diff -- vllm/models/inkling2/nvidia/ops/attention_sm90.py
@@ -0,0 +1,311 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Inkling2 relative-bias paged attention for Hopper (Triton).
+Stands in for tml_fa4 (prefill) and the tcgen05 decode/verify kernel of
+`ops/attention.py`, reading the same sheared relative logits of
+`attention_prologue`: column `c` of token `t` holds key
diff -- vllm/models/inkling2/nvidia/ops/moe_sm90.py
@@ -0,0 +1,195 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Inkling2 expert GEMMs for Hopper (Triton), in place of `trtllm_bmm.bmm`.
+They read the same tile-padded expert rows and block scales (R8c4 / R128c4)
+as the TRT-LLM-gen GEMMs, and row-major (unshuffled) expert weights. Both
+operands are dequantized exactly (NVFP4 to fp16, MXFP8 to bf16: an e2m1 or
diff -- vllm/models/inkling2/nvidia/ops/attention.py
@@ -20,6 +20,9 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling2/nvidia/ops/attention_sm90.py` added +311/-0; `vllm/models/inkling2/nvidia/ops/moe_sm90.py` added +195/-0; `vllm/models/inkling2/nvidia/ops/attention.py` modified +95/-29; `vllm/models/inkling2/nvidia/ops/nvfp4.py` modified +50/-0; `vllm/models/inkling2/nvidia/attention.py` modified +23/-1; `vllm/models/inkling2/nvidia/moe.py` modified +15/-8
  - tests: `tests/models/inkling2/test_attention.py` modified +48/-22; `tests/models/inkling2/test_moe.py` modified +22/-8
- Risk and verification: The selected diff files include tests in `tests/models/inkling2/test_attention.py`, `tests/models/inkling2/test_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #68761 - [Model][Perf] Inkling 2: Humming expert GEMMs on Hopper

- Link: https://github.com/vllm-project/vllm/pull/68761
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/inkling2/test_moe.py`, `vllm/models/inkling2/nvidia/moe.py`, `vllm/models/inkling2/nvidia/ops/moe_sm90.py`, `vllm/models/inkling2/nvidia/ops/trtllm_bmm.py`; associated commits `2359b442c687`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +448/-225, 851 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling2/nvidia/ops/moe_sm90.py` modified +282/-167 (449 lines); hunks: -1,195 +1,310; symbols: _dequant_e2m1, _dequant_e4m3, _select_kernel, _expand_scales, touching `_dequant_e2m1, _dequant_e4m3, _select_kernel`; `tests/models/inkling2/test_moe.py` modified +95/-35 (130 lines); hunks: -16,7 +16,6; -30,6 +29,10; symbols: dequant_mxfp8, unswizzle_block_scales, unshuffle_rows, test_shuffle_rows_matches_flashinfer, touching `dequant_mxfp8, unswizzle_block_scales, unshuffle_rows`; `vllm/models/inkling2/nvidia/moe.py` modified +70/-22 (92 lines); hunks: -26,7 +26,7; -141,8 +141,9 @@ def __init__(self, config, quant_format: QuantFormat) -> None:; symbols: __init__, _load_full, process_weights_after_loading, plan, touching `__init__, _load_full, process_weights_after_loading`; `vllm/models/inkling2/nvidia/ops/trtllm_bmm.py` modified +1/-1 (2 lines); hunks: -125,7 +125,7 @@ def expert_plan(; symbols: expert_plan, touching `expert_plan`.
- Code diff details:
  - `vllm/models/inkling2/nvidia/ops/moe_sm90.py` modified +282/-167 (449 lines); hunks: -1,195 +1,310; symbols: _dequant_e2m1, _dequant_e4m3, _select_kernel, _expand_scales
  - `tests/models/inkling2/test_moe.py` modified +95/-35 (130 lines); hunks: -16,7 +16,6; -30,6 +29,10; symbols: dequant_mxfp8, unswizzle_block_scales, unshuffle_rows, test_shuffle_rows_matches_flashinfer
  - `vllm/models/inkling2/nvidia/moe.py` modified +70/-22 (92 lines); hunks: -26,7 +26,7; -141,8 +141,9 @@ def __init__(self, config, quant_format: QuantFormat) -> None:; symbols: __init__, _load_full, process_weights_after_loading, plan
  - `vllm/models/inkling2/nvidia/ops/trtllm_bmm.py` modified +1/-1 (2 lines); hunks: -125,7 +125,7 @@ def expert_plan(; symbols: expert_plan
- Key code excerpts:

```diff
diff -- vllm/models/inkling2/nvidia/ops/moe_sm90.py
@@ -1,195 +1,310 @@
-"""Inkling2 expert GEMMs for Hopper (Triton), in place of `trtllm_bmm.bmm`.
-They read the same tile-padded expert rows and block scales (R8c4 / R128c4)
-as the TRT-LLM-gen GEMMs, and row-major (unshuffled) expert weights. Both
-operands are dequantized exactly (NVFP4 to fp16, MXFP8 to bf16: an e2m1 or
-e4m3 value times its block scale needs at most 8 significant bits), so the
-products match the block-scaled MMA; the fp32 row and expert scales apply to
diff -- tests/models/inkling2/test_moe.py
@@ -16,7 +16,6 @@
-import vllm.models.inkling2.nvidia.ops.moe_sm90 as moe_sm90  # noqa: E402
@@ -30,6 +29,10 @@
+from vllm.models.inkling2.nvidia.ops.moe_sm90 import (  # noqa: E402
+    HummingExperts,
+    select_experts,
+)
diff -- vllm/models/inkling2/nvidia/moe.py
@@ -26,7 +26,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling2/nvidia/ops/moe_sm90.py` modified +282/-167; `vllm/models/inkling2/nvidia/moe.py` modified +70/-22; `vllm/models/inkling2/nvidia/ops/trtllm_bmm.py` modified +1/-1
  - tests: `tests/models/inkling2/test_moe.py` modified +95/-35
- Risk and verification: The selected diff files include tests in `tests/models/inkling2/test_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #68864 - [Recipe] Inkling 2 Small: serve from nightly and add Hopper (H200)

- Link: https://github.com/vllm-project/vllm/pull/68864
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/thinkingmachines/Inkling-2-Small-MXFP8.yaml`, `recipes/models/thinkingmachines/Inkling-2-Small.yaml`; associated commits `f7a4370530b7`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 2 files, +182/-9, 255 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/thinkingmachines/Inkling-2-Small-MXFP8.yaml` added +146/-0 (146 lines); hunks: -0,0 +1,146; `recipes/models/thinkingmachines/Inkling-2-Small.yaml` modified +36/-9 (45 lines); hunks: -5,7 +5,7 @@ meta:; -13,19 +13,17 @@ meta:.
- Code diff details:
  - `recipes/models/thinkingmachines/Inkling-2-Small-MXFP8.yaml` added +146/-0 (146 lines); hunks: -0,0 +1,146
  - `recipes/models/thinkingmachines/Inkling-2-Small.yaml` modified +36/-9 (45 lines); hunks: -5,7 +5,7 @@ meta:; -13,19 +13,17 @@ meta:
- Key code excerpts:

```diff
diff -- recipes/models/thinkingmachines/Inkling-2-Small-MXFP8.yaml
@@ -0,0 +1,146 @@
+# yaml-language-server: $schema=https://recipes.vllm.ai/recipe.schema.json
+meta:
+  title: "Inkling 2 Small MXFP8"
+  slug: "inkling-2-small-mxfp8"
+  provider: "Thinking Machines Lab"
+  description: "MXFP8 checkpoint of Inkling 2 Small, the multimodal (text and image in, text out) MoE from Thinking Machines Lab with 594B total and 17B active parameters, up to 1
diff -- recipes/models/thinkingmachines/Inkling-2-Small.yaml
@@ -5,7 +5,7 @@ meta:
-  date_updated: 2026-11-17
+  date_updated: 2026-11-20
@@ -13,19 +13,17 @@ meta:
+    - thinkingmachines/Inkling-2-Small-MXFP8
+    h200: verified
-  docker_image: "vllm/vllm-openai:inkling-2-small"
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/thinkingmachines/Inkling-2-Small-MXFP8.yaml` added +146/-0; `recipes/models/thinkingmachines/Inkling-2-Small.yaml` modified +36/-9
- Risk and verification: The matched documentation or recipe is in `recipes/models/thinkingmachines/Inkling-2-Small-MXFP8.yaml`, `recipes/models/thinkingmachines/Inkling-2-Small.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #68975 - [Model] Use upstream Transformers configs for Inkling

- Link: https://github.com/vllm-project/vllm/pull/68975
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/inkling/test_contract_validation.py`, `tests/models/inkling/test_fa4_warmup.py`, `vllm/models/inkling/amd/attention.py`, `vllm/models/inkling/amd/model.py`, `vllm/models/inkling/amd/moe.py` and 12 files; associated commits `c78f57f74599`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 18 files, +86/-500, 1097 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling/amd/model.py` modified +15/-15 (30 lines); hunks: -10,6 +10,7; -45,7 +46,6; symbols: _sconv_add_norm, InklingDecoderLayer, __init__, InklingModel, touching `_sconv_add_norm, InklingDecoderLayer, __init__`; `vllm/models/inkling/nvidia/model.py` modified +15/-15 (30 lines); hunks: -10,6 +10,7; -46,7 +47,6; symbols: _sconv_add_norm, InklingDecoderLayer, __init__, InklingModel, touching `_sconv_add_norm, InklingDecoderLayer, __init__`; `tests/models/inkling/test_contract_validation.py` modified +2/-20 (22 lines); hunks: -3,15 +3,11; -34,28 +30,14 @@ def test_vision_scale_plan_breaks_assignment_ties_in_order():; symbols: test_vision_scale_plan_breaks_assignment_ties_in_order, test_enabled_tower_requires_architecture_fields, test_inkling_raw_2d_audio_is_rejected_as_ambiguous, test_inkling_mtp_chain_norm_is_disabled_by_default, touching `test_vision_scale_plan_breaks_assignment_ties_in_order, test_enabled_tower_requires_architecture_fields, test_inkling_raw_2d_audio_is_rejected_as_ambiguous`; `vllm/models/inkling/amd/mtp.py` modified +6/-6 (12 lines); hunks: -24,6 +24,7; -35,7 +36,6; symbols: InklingMTPDepthLayer, __init__, InklingMultiTokenPredictor, InklingMTP, touching `InklingMTPDepthLayer, __init__, InklingMultiTokenPredictor`.
- Code diff details:
  - `vllm/models/inkling/amd/model.py` modified +15/-15 (30 lines); hunks: -10,6 +10,7; -45,7 +46,6; symbols: _sconv_add_norm, InklingDecoderLayer, __init__, InklingModel
  - `vllm/models/inkling/nvidia/model.py` modified +15/-15 (30 lines); hunks: -10,6 +10,7; -46,7 +47,6; symbols: _sconv_add_norm, InklingDecoderLayer, __init__, InklingModel
  - `tests/models/inkling/test_contract_validation.py` modified +2/-20 (22 lines); hunks: -3,15 +3,11; -34,28 +30,14 @@ def test_vision_scale_plan_breaks_assignment_ties_in_order():; symbols: test_vision_scale_plan_breaks_assignment_ties_in_order, test_enabled_tower_requires_architecture_fields, test_inkling_raw_2d_audio_is_rejected_as_ambiguous, test_inkling_mtp_chain_norm_is_disabled_by_default
  - `vllm/models/inkling/amd/mtp.py` modified +6/-6 (12 lines); hunks: -24,6 +24,7; -35,7 +36,6; symbols: InklingMTPDepthLayer, __init__, InklingMultiTokenPredictor, InklingMTP
  - `vllm/models/inkling/common/mm_preprocess.py` modified +5/-7 (12 lines); hunks: -12,7 +12,7; -33,8 +33,6; symbols: _rescale_image, inkling_vision_enabled, inkling_audio_enabled
- Key code excerpts:

```diff
diff -- vllm/models/inkling/amd/model.py
@@ -10,6 +10,7 @@
+from transformers import InklingConfig, InklingTextConfig
@@ -45,7 +46,6 @@
-from ..configs import InklingMMConfig, InklingModelConfig
@@ -88,7 +88,7 @@ def _sconv_add_norm(
-        config: InklingModelConfig,
+        config: InklingTextConfig,
diff -- vllm/models/inkling/nvidia/model.py
@@ -10,6 +10,7 @@
+from transformers import InklingConfig, InklingTextConfig
@@ -46,7 +47,6 @@
-from ..configs import InklingMMConfig, InklingModelConfig
@@ -126,7 +126,7 @@ def _sconv_add_norm(
-        config: InklingModelConfig,
+        config: InklingTextConfig,
diff -- tests/models/inkling/test_contract_validation.py
@@ -3,15 +3,11 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling/amd/model.py` modified +15/-15; `vllm/models/inkling/nvidia/model.py` modified +15/-15; `vllm/models/inkling/amd/mtp.py` modified +6/-6; `vllm/models/inkling/common/mm_preprocess.py` modified +5/-7; `vllm/models/inkling/nvidia/mtp.py` modified +6/-6; `vllm/models/inkling/amd/moe.py` modified +4/-6
  - tests: `tests/models/inkling/test_contract_validation.py` modified +2/-20
- Risk and verification: The selected diff files include tests in `tests/models/inkling/test_contract_validation.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #69027 - [Recipe] Add Inkling 2 Mini

- Link: https://github.com/vllm-project/vllm/pull/69027
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/thinkingmachines/Inkling-2-Mini.yaml`; associated commits `d53154d9f354`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +168/-0, 169 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/thinkingmachines/Inkling-2-Mini.yaml` added +168/-0 (168 lines); hunks: -0,0 +1,168.
- Code diff details:
  - `recipes/models/thinkingmachines/Inkling-2-Mini.yaml` added +168/-0 (168 lines); hunks: -0,0 +1,168
- Key code excerpts:

```diff
diff -- recipes/models/thinkingmachines/Inkling-2-Mini.yaml
@@ -0,0 +1,168 @@
+# yaml-language-server: $schema=https://recipes.vllm.ai/recipe.schema.json
+meta:
+  title: "Inkling 2 Mini"
+  slug: "inkling-2-mini"
+  provider: "Thinking Machines Lab"
+  description: "Looped multimodal (text and image in, text out) MoE from Thinking Machines Lab with 26B total and 3.5B active parameters and up to 1M context: its 12 middle layers
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/thinkingmachines/Inkling-2-Mini.yaml` added +168/-0
- Risk and verification: The matched documentation or recipe is in `recipes/models/thinkingmachines/Inkling-2-Mini.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #69039 - [Recipe] Inkling 2 Mini: serve the full 1M context on one GPU

- Link: https://github.com/vllm-project/vllm/pull/69039
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/thinkingmachines/Inkling-2-Mini.yaml`; associated commits `b13eb01d790a`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +12/-7, 36 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/thinkingmachines/Inkling-2-Mini.yaml` modified +12/-7 (19 lines); hunks: -71,12 +71,17 @@ compatible_strategies:; -115,10 +120,10 @@ guide: |.
- Code diff details:
  - `recipes/models/thinkingmachines/Inkling-2-Mini.yaml` modified +12/-7 (19 lines); hunks: -71,12 +71,17 @@ compatible_strategies:; -115,10 +120,10 @@ guide: |
- Key code excerpts:

```diff
diff -- recipes/models/thinkingmachines/Inkling-2-Mini.yaml
@@ -71,12 +71,17 @@ compatible_strategies:
-  # One GB200 serves the model. Verified with contexts up to 262,144 tokens;
-  # the full 1M context was verified at TP4 (see the guide).
+  # One GPU serves the model's full 1M context (a GB200 holds ~1.8 concurrent
+  # 1M-token requests; ~69 KB of cache per token). H100 (80 GB) and DGX Spark
+  # (128 GB shared with the host) keep a 262,144-token cap.
-      blackwell:
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/thinkingmachines/Inkling-2-Mini.yaml` modified +12/-7
- Risk and verification: The matched documentation or recipe is in `recipes/models/thinkingmachines/Inkling-2-Mini.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #69028 - [Model] Add Inkling 2 Mini

- Link: https://github.com/vllm-project/vllm/pull/69028
- Status/date: merged / 2026-11-21
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/chat/src/multimodal/models/inkling2.rs`, `tests/models/inkling2/test_allreduce.py`, `tests/models/inkling2/test_attention.py`, `tests/models/inkling2/test_core_ops.py`, `tests/models/inkling2/test_dspark.py` and 35 files; associated commits `ab18334a4f60`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 54 files, +2920/-363, 5157 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling2/nvidia/loop.py` added +403/-0 (403 lines); hunks: -0,0 +1,403; symbols: Inkling2MessageController, __init__, forward, Inkling2LoopDecoderLayer, touching `Inkling2MessageController, __init__, forward`; `tests/models/inkling2/test_model.py` modified +338/-5 (343 lines); hunks: -2,21 +2,31; -57,13 +67,197; symbols: test_tiny_model_generates, _tiny_looped_llm, _prompt_logprobs, test_tiny_looped_model_decode_matches_prefill, touching `test_tiny_model_generates, _tiny_looped_llm, _prompt_logprobs`; `tests/models/inkling2/test_core_ops.py` modified +228/-12 (240 lines); hunks: -3,11 +3,13; -17,6 +19,7; symbols: test_rms_norm_rounds_once_to_bf16, test_loop_norm_preserves_stacked_reference_and_graph, reference, _clip, touching `test_rms_norm_rounds_once_to_bf16, test_loop_norm_preserves_stacked_reference_and_graph, reference`; `vllm/models/inkling2/nvidia/ops/moe_sm120.py` added +234/-0 (234 lines); hunks: -0,0 +1,234; symbols: _expert_gemm, _dequant_e4m3, _expand_scales, _mxfp8_gemm, touching `_expert_gemm, _dequant_e4m3, _expand_scales`.
- Code diff details:
  - `vllm/models/inkling2/nvidia/loop.py` added +403/-0 (403 lines); hunks: -0,0 +1,403; symbols: Inkling2MessageController, __init__, forward, Inkling2LoopDecoderLayer
  - `tests/models/inkling2/test_model.py` modified +338/-5 (343 lines); hunks: -2,21 +2,31; -57,13 +67,197; symbols: test_tiny_model_generates, _tiny_looped_llm, _prompt_logprobs, test_tiny_looped_model_decode_matches_prefill
  - `tests/models/inkling2/test_core_ops.py` modified +228/-12 (240 lines); hunks: -3,11 +3,13; -17,6 +19,7; symbols: test_rms_norm_rounds_once_to_bf16, test_loop_norm_preserves_stacked_reference_and_graph, reference, _clip
  - `vllm/models/inkling2/nvidia/ops/moe_sm120.py` added +234/-0 (234 lines); hunks: -0,0 +1,234; symbols: _expert_gemm, _dequant_e4m3, _expand_scales, _mxfp8_gemm
  - `vllm/models/inkling2/nvidia/attention.py` modified +128/-28 (156 lines); hunks: -26,7 +26,11; -106,12 +110,73 @@ def get_builder_cls() -> type[FlashAttentionMetadataBuilder]:; symbols: get_builder_cls, _kv_cache_layer_config, Inkling2AttentionPassCache, __init__
- Key code excerpts:

```diff
diff -- vllm/models/inkling2/nvidia/loop.py
@@ -0,0 +1,403 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Looped Inkling2 checkpoints (`loop_config`).
+The core layers `[core_start, core_end)` run `num_passes` times: a prelude,
+then each pass from the AttnRes state after the prelude, then the coda from
+the last pass's state. Each pass of a core layer has its own KV and
diff -- tests/models/inkling2/test_model.py
@@ -2,21 +2,31 @@
+import copy
+from typing import Any
+from vllm.distributed import cleanup_dist_env_and_memory
+from vllm.models.inkling2.configs import (
+    Inkling2DSparkConfig,
+    Inkling2LoopMMConfig,
diff -- tests/models/inkling2/test_core_ops.py
@@ -3,11 +3,13 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling2/nvidia/loop.py` added +403/-0; `vllm/models/inkling2/nvidia/ops/moe_sm120.py` added +234/-0; `vllm/models/inkling2/nvidia/attention.py` modified +128/-28; `vllm/models/inkling2/nvidia/ops/loop.py` added +132/-0; `vllm/models/inkling2/nvidia/ops/sconv.py` modified +125/-3
  - tests: `tests/models/inkling2/test_model.py` modified +338/-5; `tests/models/inkling2/test_core_ops.py` modified +228/-12; `tests/models/inkling2/test_moe.py` modified +122/-21
- Risk and verification: The selected diff files include tests in `tests/models/inkling2/test_model.py`, `tests/models/inkling2/test_core_ops.py`, `tests/models/inkling2/test_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #69021 - [Perf][Model] Inkling 2: keep the TMA k_group_partials path on SM12x

- Link: https://github.com/vllm-project/vllm/pull/69021
- Status/date: merged / 2026-11-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/inkling2/nvidia/ops/linear.py`; associated commits `c32251b5d192`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +4/-3, 24 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling2/nvidia/ops/linear.py` modified +4/-3 (7 lines); hunks: -214,11 +214,12 @@ def k_group_partials(; -231,7 +232,7 @@ def k_group_partials(; symbols: k_group_partials, touching `k_group_partials`.
- Code diff details:
  - `vllm/models/inkling2/nvidia/ops/linear.py` modified +4/-3 (7 lines); hunks: -214,11 +214,12 @@ def k_group_partials(; -231,7 +232,7 @@ def k_group_partials(; symbols: k_group_partials
- Key code excerpts:

```diff
diff -- vllm/models/inkling2/nvidia/ops/linear.py
@@ -214,11 +214,12 @@ def k_group_partials(
-    if tokens >= TMA_MIN_TOKENS and not sm120:
+    if tokens >= TMA_MIN_TOKENS:
-        block_n = 64 if tokens < 4096 else 128
+        # SM12x allows ~99 KiB of shared memory per block: two 48 KiB stages fit.
+        block_n = 64 if tokens < 4096 or sm120 else 128
@@ -231,7 +232,7 @@ def k_group_partials(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling2/nvidia/ops/linear.py` modified +4/-3
- Risk and verification: Runtime changes concentrate in `vllm/models/inkling2/nvidia/ops/linear.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #69168 - [Perf][Inkling2-Mini] Improve small M GEMM on 5090 (sm120)

- Link: https://github.com/vllm-project/vllm/pull/69168
- Status/date: merged / 2026-11-22
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/inkling2/test_core_ops.py`, `vllm/models/inkling2/nvidia/attention.py`, `vllm/models/inkling2/nvidia/loop.py`, `vllm/models/inkling2/nvidia/model.py`, `vllm/models/inkling2/nvidia/ops/linear.py` and 7 files; associated commits `8c17e4692a7c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +391/-128, 607 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling2/nvidia/ops/ll_gemm_sm120.py` added +362/-0 (362 lines); hunks: -0,0 +1,362; symbols: _ll_gemm_kernel, _segment_input, _qkv_bmm_kernel, _Config, touching `_ll_gemm_kernel, _segment_input, _qkv_bmm_kernel`; `vllm/models/inkling2/nvidia/loop.py` modified +9/-6 (15 lines); hunks: -28,6 +28,7; -121,12 +122,14 @@ def blend(; symbols: blend, touching `blend`; `vllm/models/inkling2/nvidia/attention.py` modified +8/-0 (8 lines); hunks: -60,6 +60,7; -339,6 +340,13 @@ def _project(; symbols: _project, touching `_project`; `tests/models/inkling2/test_core_ops.py` modified +3/-3 (6 lines); hunks: -606,9 +606,9 @@ def test_attention_prologue_stores_low_precision_kv_without_...; -619,7 +619,7 @@ def test_sm12x_gemv_projection_and_graph(tokens, shape, dtype):; symbols: test_attention_prologue_stores_low_precision_kv_without_touching_padding, test_sm12x_gemv_projection_and_graph, test_sm12x_ll_gemm_projection_and_graph, run, touching `test_attention_prologue_stores_low_precision_kv_without_touching_padding, test_sm12x_gemv_projection_and_graph, test_sm12x_ll_gemm_projection_and_graph`.
- Code diff details:
  - `vllm/models/inkling2/nvidia/ops/ll_gemm_sm120.py` added +362/-0 (362 lines); hunks: -0,0 +1,362; symbols: _ll_gemm_kernel, _segment_input, _qkv_bmm_kernel, _Config
  - `vllm/models/inkling2/nvidia/loop.py` modified +9/-6 (15 lines); hunks: -28,6 +28,7; -121,12 +122,14 @@ def blend(; symbols: blend
  - `vllm/models/inkling2/nvidia/attention.py` modified +8/-0 (8 lines); hunks: -60,6 +60,7; -339,6 +340,13 @@ def _project(; symbols: _project
  - `tests/models/inkling2/test_core_ops.py` modified +3/-3 (6 lines); hunks: -606,9 +606,9 @@ def test_attention_prologue_stores_low_precision_kv_without_...; -619,7 +619,7 @@ def test_sm12x_gemv_projection_and_graph(tokens, shape, dtype):; symbols: test_attention_prologue_stores_low_precision_kv_without_touching_padding, test_sm12x_gemv_projection_and_graph, test_sm12x_ll_gemm_projection_and_graph, run
  - `vllm/models/inkling2/nvidia/model.py` modified +3/-3 (6 lines); hunks: -71,7 +71,7; -93,9 +93,9 @@ def _apply_head(self, lm_head, hidden_states, embedding_bias):; symbols: _apply_head
- Key code excerpts:

```diff
diff -- vllm/models/inkling2/nvidia/ops/ll_gemm_sm120.py
@@ -0,0 +1,362 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Low-M BF16 tensor-core projections for SM120/SM121: batched `x @ w.T` with
+deterministic split-K for narrow outputs, and a grouped q/k/v projection."""
+import functools
+from typing import NamedTuple
diff -- vllm/models/inkling2/nvidia/loop.py
@@ -28,6 +28,7 @@
+from .ops.ll_gemm_sm120 import sm12x_bf16_ll_gemm, use_sm12x_bf16_ll_gemm
@@ -121,12 +122,14 @@ def blend(
-        hidden = torch.bmm(pair, self.controller_down[streams].transpose(1, 2))
-        gain_forget = torch.bmm(
-            hidden,
-            self.controller_gain_forget[streams].transpose(1, 2),
diff -- vllm/models/inkling2/nvidia/attention.py
@@ -60,6 +60,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling2/nvidia/ops/ll_gemm_sm120.py` added +362/-0; `vllm/models/inkling2/nvidia/loop.py` modified +9/-6; `vllm/models/inkling2/nvidia/attention.py` modified +8/-0; `vllm/models/inkling2/nvidia/model.py` modified +3/-3; `vllm/models/inkling2/nvidia/ops/linear.py` modified +3/-3; `vllm/models/inkling2/nvidia/sconv.py` modified +3/-0
  - tests: `tests/models/inkling2/test_core_ops.py` modified +3/-3
- Risk and verification: The selected diff files include tests in `tests/models/inkling2/test_core_ops.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #69296 - [Recipe] Inkling 2 Mini: use the nightly image

- Link: https://github.com/vllm-project/vllm/pull/69296
- Status/date: merged / 2026-11-23
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/thinkingmachines/Inkling-2-Mini.yaml`; associated commits `edccd1e39ede`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +4/-7, 32 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/thinkingmachines/Inkling-2-Mini.yaml` modified +4/-7 (11 lines); hunks: -5,7 +5,7 @@ meta:; -26,11 +26,7 @@ model:.
- Code diff details:
  - `recipes/models/thinkingmachines/Inkling-2-Mini.yaml` modified +4/-7 (11 lines); hunks: -5,7 +5,7 @@ meta:; -26,11 +26,7 @@ model:
- Key code excerpts:

```diff
diff -- recipes/models/thinkingmachines/Inkling-2-Mini.yaml
@@ -5,7 +5,7 @@ meta:
-  date_updated: 2026-11-20
+  date_updated: 2026-11-22
@@ -26,11 +26,7 @@ model:
-  docker_image: "vllm/vllm-openai:inkling-2-mini"
-  install:
-    docker:
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/thinkingmachines/Inkling-2-Mini.yaml` modified +4/-7
- Risk and verification: The matched documentation or recipe is in `recipes/models/thinkingmachines/Inkling-2-Mini.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #69297 - [Bugfix][Parser] Stream long Inkling tool arguments without re-parsing

- Link: https://github.com/vllm-project/vllm/pull/69297
- Status/date: merged / 2026-11-26
- Trace source: `git log --name-only -- <model-files>` found it through `tests/parser/engine/test_inkling.py`, `vllm/parser/inkling.py`; associated commits `89c908a1b81c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +156/-1, 199 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/parser/engine/test_inkling.py` modified +93/-1 (94 lines); hunks: -9,6 +9,7; -33,7 +34,12; symbols: test_non_object_args_rejected, _long_tool_block, TestArgValueExtender, test_long_call_streams_non_streaming_arguments, touching `test_non_object_args_rejected, _long_tool_block, TestArgValueExtender`; `vllm/parser/inkling.py` modified +63/-0 (63 lines); hunks: -44,6 +44,7; -120,6 +121,67 @@ def _inkling_arg_converter(raw_args: str, partial: bool) ->...; symbols: _inkling_arg_converter, _inkling_arg_value_extender, extend, inkling_config, touching `_inkling_arg_converter, _inkling_arg_value_extender, extend`.
- Code diff details:
  - `tests/parser/engine/test_inkling.py` modified +93/-1 (94 lines); hunks: -9,6 +9,7; -33,7 +34,12; symbols: test_non_object_args_rejected, _long_tool_block, TestArgValueExtender, test_long_call_streams_non_streaming_arguments
  - `vllm/parser/inkling.py` modified +63/-0 (63 lines); hunks: -44,6 +44,7; -120,6 +121,67 @@ def _inkling_arg_converter(raw_args: str, partial: bool) ->...; symbols: _inkling_arg_converter, _inkling_arg_value_extender, extend, inkling_config
- Key code excerpts:

```diff
diff -- tests/parser/engine/test_inkling.py
@@ -9,6 +9,7 @@
+import dataclasses
@@ -33,7 +34,12 @@
-from vllm.parser.inkling import InklingParser, _inkling_arg_converter, inkling_config
+from vllm.parser.inkling import (
+    InklingParser,
+    _inkling_arg_converter,
diff -- vllm/parser/inkling.py
@@ -44,6 +44,7 @@
+    ArgValueExtender,
@@ -120,6 +121,67 @@ def _inkling_arg_converter(raw_args: str, partial: bool) -> str:
+def _inkling_arg_value_extender(raw_args: str) -> ArgValueExtender | None:
+    """Extend the open trailing value of the `args` object until it closes.
+    `_inkling_arg_converter` returns a verbatim span of `raw_args`, so while
+    the last member value is open every delta appends to the converted JSON
```

- Extracted files (not manually reviewed):
  - tests: `tests/parser/engine/test_inkling.py` modified +93/-1
  - runtime: `vllm/parser/inkling.py` modified +63/-0
- Risk and verification: The selected diff files include tests in `tests/parser/engine/test_inkling.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #70246 - [Bugfix][Inkling2] Read the conv cache in short_conv prefill tiles that end in padding

- Link: https://github.com/vllm-project/vllm/pull/70246
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/inkling2/test_core_ops.py`, `vllm/models/inkling2/nvidia/ops/sconv.py`; associated commits `da11057ed97a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +29/-21, 103 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/inkling2/test_core_ops.py` modified +23/-16 (39 lines); hunks: -8,6 +8,7; -314,9 +315,10 @@ def _dense_conv(x, weight, dyn):; symbols: _dense_conv, _chunked_steps, _conv_cache_and_table, touching `_dense_conv, _chunked_steps, _conv_cache_and_table`; `vllm/models/inkling2/nvidia/ops/sconv.py` modified +6/-5 (11 lines); hunks: -336,11 +336,12 @@ def _sconv_kernel(; symbols: _sconv_kernel, touching `_sconv_kernel`.
- Code diff details:
  - `tests/models/inkling2/test_core_ops.py` modified +23/-16 (39 lines); hunks: -8,6 +8,7; -314,9 +315,10 @@ def _dense_conv(x, weight, dyn):; symbols: _dense_conv, _chunked_steps, _conv_cache_and_table
  - `vllm/models/inkling2/nvidia/ops/sconv.py` modified +6/-5 (11 lines); hunks: -336,11 +336,12 @@ def _sconv_kernel(; symbols: _sconv_kernel
- Key code excerpts:

```diff
diff -- tests/models/inkling2/test_core_ops.py
@@ -8,6 +8,7 @@
+import torch.nn.functional as F
@@ -314,9 +315,10 @@ def _dense_conv(x, weight, dyn):
-    lengths_steps, block_table, block
+    lengths_steps, block_table, block, pad=0
-    """Yield per-step conv metadata for chunked prefill + decode."""
+    """Yield per-step conv metadata for chunked prefill + decode, with `pad`
diff -- vllm/models/inkling2/nvidia/ops/sconv.py
@@ -336,11 +336,12 @@ def _sconv_kernel(
-        # Request starts are non-decreasing: no token of the tile is among the
-        # first W - 1 of its request unless the last token's request starts
-        # after first - (W - 1).
-        last = tl.minimum(first + BT, T) - 1
-        tile_reads_cache = tl.load(qstart_ptr + last) > first - (W - 1)
+        # Request starts are non-decreasing over real tokens, and padding
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/inkling2/test_core_ops.py` modified +23/-16
  - runtime: `vllm/models/inkling2/nvidia/ops/sconv.py` modified +6/-5
- Risk and verification: The selected diff files include tests in `tests/models/inkling2/test_core_ops.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #69165 - [Model][Hardware] Inkling 2: run on Ampere and Ada (SM80/SM86/SM89)

- Link: https://github.com/vllm-project/vllm/pull/69165
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/thinkingmachines/Inkling-2-Mini.yaml`, `vllm/models/inkling2/nvidia/ops/attention.py`, `vllm/models/inkling2/nvidia/ops/attn_res.py`, `vllm/models/inkling2/nvidia/ops/conv_mix.py`, `vllm/models/inkling2/nvidia/ops/linear.py` and 9 files; associated commits `8c102bebd5bc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +74/-34, 379 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling2/nvidia/ops/linear.py` modified +24/-11 (35 lines); hunks: -8,6 +8,7; -128,10 +129,12 @@ def _k_group_kernel(; symbols: _k_group_kernel, _k_group_sum_kernel, k_group_partials, touching `_k_group_kernel, _k_group_sum_kernel, k_group_partials`; `vllm/models/inkling2/nvidia/ops/sconv.py` modified +19/-8 (27 lines); hunks: -25,6 +25,7; -214,6 +215,7 @@ def _conv(; symbols: _conv, _sconv_kernel, short_conv, touching `_conv, _sconv_kernel, short_conv`; `vllm/models/inkling2/nvidia/ops/attention.py` modified +9/-4 (13 lines); hunks: -16,6 +16,7; -284,8 +285,10 @@ def _gate_sink_kernel(; symbols: _gate_sink_kernel, gate_sink, _rel_decode_combine_kernel, _decode_attention, touching `_gate_sink_kernel, gate_sink, _rel_decode_combine_kernel`; `vllm/models/inkling2/nvidia/ops/attn_res.py` modified +8/-3 (11 lines); hunks: -13,6 +13,7; -73,8 +74,10 @@ def _attn_res_kernel(; symbols: _attn_res_kernel, _attn_res_row_kernel, attn_res, touching `_attn_res_kernel, _attn_res_row_kernel, attn_res`.
- Code diff details:
  - `vllm/models/inkling2/nvidia/ops/linear.py` modified +24/-11 (35 lines); hunks: -8,6 +8,7; -128,10 +129,12 @@ def _k_group_kernel(; symbols: _k_group_kernel, _k_group_sum_kernel, k_group_partials
  - `vllm/models/inkling2/nvidia/ops/sconv.py` modified +19/-8 (27 lines); hunks: -25,6 +25,7; -214,6 +215,7 @@ def _conv(; symbols: _conv, _sconv_kernel, short_conv
  - `vllm/models/inkling2/nvidia/ops/attention.py` modified +9/-4 (13 lines); hunks: -16,6 +16,7; -284,8 +285,10 @@ def _gate_sink_kernel(; symbols: _gate_sink_kernel, gate_sink, _rel_decode_combine_kernel, _decode_attention
  - `vllm/models/inkling2/nvidia/ops/attn_res.py` modified +8/-3 (11 lines); hunks: -13,6 +13,7; -73,8 +74,10 @@ def _attn_res_kernel(; symbols: _attn_res_kernel, _attn_res_row_kernel, attn_res
  - `vllm/models/inkling2/nvidia/ops/moe.py` modified +6/-3 (9 lines); hunks: -7,6 +7,7; -1068,9 +1069,11 @@ def _combine_kernel(; symbols: _combine_kernel, _combine
- Key code excerpts:

```diff
diff -- vllm/models/inkling2/nvidia/ops/linear.py
@@ -8,6 +8,7 @@
+from vllm.utils.mem_utils import get_max_shared_memory_bytes
@@ -128,10 +129,12 @@ def _k_group_kernel(
+    launch_pdl: tl.constexpr,
-    tl.extra.cuda.gdc_wait()
+    if launch_pdl:
+        tl.extra.cuda.gdc_wait()
diff -- vllm/models/inkling2/nvidia/ops/sconv.py
@@ -25,6 +25,7 @@
+from vllm.platforms import current_platform
@@ -214,6 +215,7 @@ def _conv(
+    launch_pdl: tl.constexpr = False,
@@ -248,7 +250,8 @@ def _conv(
-        tl.extra.cuda.gdc_wait()
+        if launch_pdl:
diff -- vllm/models/inkling2/nvidia/ops/attention.py
@@ -16,6 +16,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling2/nvidia/ops/linear.py` modified +24/-11; `vllm/models/inkling2/nvidia/ops/sconv.py` modified +19/-8; `vllm/models/inkling2/nvidia/ops/attention.py` modified +9/-4; `vllm/models/inkling2/nvidia/ops/attn_res.py` modified +8/-3; `vllm/models/inkling2/nvidia/ops/moe.py` modified +6/-3; `vllm/models/inkling2/nvidia/ops/conv_mix.py` modified +2/-2
  - docs: `recipes/models/thinkingmachines/Inkling-2-Mini.yaml` modified +4/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/inkling2/nvidia/ops/linear.py`, `vllm/models/inkling2/nvidia/ops/sconv.py`, `vllm/models/inkling2/nvidia/ops/attention.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #69960 - [Model][Hardware] Inkling: relative attention on SM8x via Inkling 2's Triton kernel

- Link: https://github.com/vllm-project/vllm/pull/69960
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/inkling/test_fa4_rel_attention.py`, `vllm/models/inkling/nvidia/attention.py`, `vllm/models/inkling/nvidia/ops/fa4_rel_attention.py`; associated commits `8c97cff059fc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +105/-17, 178 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling/nvidia/ops/fa4_rel_attention.py` modified +99/-0 (99 lines); hunks: -33,6 +33,89 @@ def _use_sheared_bias() -> bool:; -167,6 +250,22 @@ def kernel(; symbols: _use_sheared_bias, shear_rel_logits, _sm80_rel_attention, _get_score_mod, touching `_use_sheared_bias, shear_rel_logits, _sm80_rel_attention`; `tests/models/inkling/test_fa4_rel_attention.py` modified +0/-16 (16 lines); hunks: -333,10 +333,6 @@ def test_score_mod_relative_attention(monkeypatch):; -358,10 +354,6 @@ def test_full_attention(seq_lens, num_heads, rel_extent):; symbols: test_score_mod_relative_attention, test_full_attention, test_chunked_prefill, test_sliding_window, touching `test_score_mod_relative_attention, test_full_attention, test_chunked_prefill`; `vllm/models/inkling/nvidia/attention.py` modified +6/-1 (7 lines); hunks: -18,6 +18,7; -174,7 +175,11 @@ def __init__(; symbols: __init__, get_attn_backend, touching `__init__, get_attn_backend`.
- Code diff details:
  - `vllm/models/inkling/nvidia/ops/fa4_rel_attention.py` modified +99/-0 (99 lines); hunks: -33,6 +33,89 @@ def _use_sheared_bias() -> bool:; -167,6 +250,22 @@ def kernel(; symbols: _use_sheared_bias, shear_rel_logits, _sm80_rel_attention, _get_score_mod
  - `tests/models/inkling/test_fa4_rel_attention.py` modified +0/-16 (16 lines); hunks: -333,10 +333,6 @@ def test_score_mod_relative_attention(monkeypatch):; -358,10 +354,6 @@ def test_full_attention(seq_lens, num_heads, rel_extent):; symbols: test_score_mod_relative_attention, test_full_attention, test_chunked_prefill, test_sliding_window
  - `vllm/models/inkling/nvidia/attention.py` modified +6/-1 (7 lines); hunks: -18,6 +18,7; -174,7 +175,11 @@ def __init__(; symbols: __init__, get_attn_backend
- Key code excerpts:

```diff
diff -- vllm/models/inkling/nvidia/ops/fa4_rel_attention.py
@@ -33,6 +33,89 @@ def _use_sheared_bias() -> bool:
+def shear_rel_logits(
+    rel_logits: torch.Tensor,
+    cu_seqlens_q: torch.Tensor,
+    cache_seqlens: torch.Tensor,
+    rel_extent: int,
+) -> torch.Tensor:
diff -- tests/models/inkling/test_fa4_rel_attention.py
@@ -333,10 +333,6 @@ def test_score_mod_relative_attention(monkeypatch):
-@pytest.mark.skipif(
-    _cap is None or _cap.major < 9,
-    reason="FA4 score-mod requires Hopper+ (SM90+)",
-)
@@ -358,10 +354,6 @@ def test_full_attention(seq_lens, num_heads, rel_extent):
-@pytest.mark.skipif(
diff -- vllm/models/inkling/nvidia/attention.py
@@ -18,6 +18,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling/nvidia/ops/fa4_rel_attention.py` modified +99/-0; `vllm/models/inkling/nvidia/attention.py` modified +6/-1
  - tests: `tests/models/inkling/test_fa4_rel_attention.py` modified +0/-16
- Risk and verification: The selected diff files include tests in `tests/models/inkling/test_fa4_rel_attention.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #69452 - [Bugfix][Model] Inkling 2: stop Triton %16 recompiles in prefill attention

- Link: https://github.com/vllm-project/vllm/pull/69452
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/inkling2/nvidia/ops/attention_sm90.py`, `vllm/models/inkling2/nvidia/ops/sconv.py`; associated commits `0ee12948bcfc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +3/-3, 27 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling2/nvidia/ops/sconv.py` modified +2/-2 (4 lines); hunks: -496,7 +496,7 @@ def shift_rel_proj(rel_proj: torch.Tensor, is_local: bool) -...; -647,7 +647,7 @@ def _attn_prologue_kernel(; symbols: shift_rel_proj, _attn_prologue_kernel, _qr_rel_kernel, touching `shift_rel_proj, _attn_prologue_kernel, _qr_rel_kernel`; `vllm/models/inkling2/nvidia/ops/attention_sm90.py` modified +1/-1 (2 lines); hunks: -56,7 +56,7 @@ def _load_fp8_kv(ptr, offsets, mask, dtype: tl.constexpr, D: t...; symbols: _load_fp8_kv, _rel_attention_kernel, touching `_load_fp8_kv, _rel_attention_kernel`.
- Code diff details:
  - `vllm/models/inkling2/nvidia/ops/sconv.py` modified +2/-2 (4 lines); hunks: -496,7 +496,7 @@ def shift_rel_proj(rel_proj: torch.Tensor, is_local: bool) -...; -647,7 +647,7 @@ def _attn_prologue_kernel(; symbols: shift_rel_proj, _attn_prologue_kernel, _qr_rel_kernel
  - `vllm/models/inkling2/nvidia/ops/attention_sm90.py` modified +1/-1 (2 lines); hunks: -56,7 +56,7 @@ def _load_fp8_kv(ptr, offsets, mask, dtype: tl.constexpr, D: t...; symbols: _load_fp8_kv, _rel_attention_kernel
- Key code excerpts:

```diff
diff -- vllm/models/inkling2/nvidia/ops/sconv.py
@@ -496,7 +496,7 @@ def shift_rel_proj(rel_proj: torch.Tensor, is_local: bool) -> torch.Tensor:
-@triton.jit
+@triton.jit(do_not_specialize_on_alignment=["T"])
@@ -647,7 +647,7 @@ def _attn_prologue_kernel(
-@triton.jit
+@triton.jit(do_not_specialize_on_alignment=["T"])
diff -- vllm/models/inkling2/nvidia/ops/attention_sm90.py
@@ -56,7 +56,7 @@ def _load_fp8_kv(ptr, offsets, mask, dtype: tl.constexpr, D: tl.constexpr):
-@triton.jit
+@triton.jit(do_not_specialize_on_alignment=["SeqLens", "num_tokens", "stride_lse_h"])
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling2/nvidia/ops/sconv.py` modified +2/-2; `vllm/models/inkling2/nvidia/ops/attention_sm90.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/inkling2/nvidia/ops/sconv.py`, `vllm/models/inkling2/nvidia/ops/attention_sm90.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #69666 - [Bugfix] Use the public Gluon reinterpret API for Inkling 2

- Link: https://github.com/vllm-project/vllm/pull/69666
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/inkling2/nvidia/ops/attention.py`; associated commits `ae5ded6f5d63`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +25/-7, 59 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling2/nvidia/ops/attention.py` modified +25/-7 (32 lines); hunks: -8,6 +8,7; -17,13 +18,15; symbols: _verify_load, _verify_p, touching `_verify_load, _verify_p`.
- Code diff details:
  - `vllm/models/inkling2/nvidia/ops/attention.py` modified +25/-7 (32 lines); hunks: -8,6 +8,7; -17,13 +18,15; symbols: _verify_load, _verify_p
- Key code excerpts:

```diff
diff -- vllm/models/inkling2/nvidia/ops/attention.py
@@ -8,6 +8,7 @@
+from packaging import version
@@ -17,13 +18,15 @@
-from vllm.triton_utils import gl, gluon, tl, tldevice, triton
+from vllm.triton_utils import HAS_TRITON, gl, gluon, tl, tldevice, triton
+TRITON_39 = HAS_TRITON and (version.parse(triton.__version__) >= version.parse("3.9.0"))
@@ -634,12 +637,27 @@ def _verify_load(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling2/nvidia/ops/attention.py` modified +25/-7
- Risk and verification: Runtime changes concentrate in `vllm/models/inkling2/nvidia/ops/attention.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #70185 - [Bugfix][Model] Enable Inkling 2 expert GEMMs on Rubin (SM107)

- Link: https://github.com/vllm-project/vllm/pull/70185
- Status/date: merged / 2026-11-28
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/inkling2/nvidia/ops/trtllm_bmm.py`; associated commits `3a0b7f12c15e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +104/-2, 134 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling2/nvidia/ops/trtllm_bmm.py` modified +97/-2 (99 lines); hunks: -46,7 +46,9 @@ def _module():; -111,6 +113,96 @@ def configs(nvfp4: bool, tile_n: int) -> dict[str, tuple[in...; symbols: _module, configs, ExpertPlan, expert_plan, touching `_module, configs, ExpertPlan`.
- Code diff details:
  - `vllm/models/inkling2/nvidia/ops/trtllm_bmm.py` modified +97/-2 (99 lines); hunks: -46,7 +46,9 @@ def _module():; -111,6 +113,96 @@ def configs(nvfp4: bool, tile_n: int) -> dict[str, tuple[in...; symbols: _module, configs, ExpertPlan, expert_plan
- Key code excerpts:

```diff
diff -- vllm/models/inkling2/nvidia/ops/trtllm_bmm.py
@@ -46,7 +46,9 @@ def _module():
-    moe = gen_trtllm_gen_fused_moe_sm100_module()
+    moe = gen_trtllm_gen_fused_moe_sm100_module(
+        enable_rubin=torch.cuda.get_device_capability() == (10, 7)
+    )
@@ -111,6 +113,96 @@ def configs(nvfp4: bool, tile_n: int) -> dict[str, tuple[int, int]]:
+# Rubin has distinct TRT-LLM-gen kernel names and MMA shapes.
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling2/nvidia/ops/trtllm_bmm.py` modified +97/-2
- Risk and verification: Runtime changes concentrate in `vllm/models/inkling2/nvidia/ops/trtllm_bmm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #70511 - [Bugfix][Frontend] Render image_pil parts in the Inkling chat renderers

- Link: https://github.com/vllm-project/vllm/pull/70511
- Status/date: merged / 2026-11-29
- Trace source: `git log --name-only -- <model-files>` found it through `tests/renderers/test_inkling.py`, `vllm/renderers/inkling_encoding.py`; associated commits `27da62b5c4d8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +21/-2, 52 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/renderers/test_inkling.py` modified +19/-0 (19 lines); hunks: -9,6 +9,7; -265,6 +266,15 @@ def test_tool_response_name_from_message(self, inkling_toke...; symbols: test_tool_response_name_from_message, test_image_pil_part, test_tool_response_image_part, test_image_marker_and_typed_parts, touching `test_tool_response_name_from_message, test_image_pil_part, test_tool_response_image_part`; `vllm/renderers/inkling_encoding.py` modified +2/-2 (4 lines); hunks: -98,9 +98,9 @@ def encode_text(self, text: str) -> list[int]: ...; symbols: encode_text, encode_special, touching `encode_text, encode_special`.
- Code diff details:
  - `tests/renderers/test_inkling.py` modified +19/-0 (19 lines); hunks: -9,6 +9,7; -265,6 +266,15 @@ def test_tool_response_name_from_message(self, inkling_toke...; symbols: test_tool_response_name_from_message, test_image_pil_part, test_tool_response_image_part, test_image_marker_and_typed_parts
  - `vllm/renderers/inkling_encoding.py` modified +2/-2 (4 lines); hunks: -98,9 +98,9 @@ def encode_text(self, text: str) -> list[int]: ...; symbols: encode_text, encode_special
- Key code excerpts:

```diff
diff -- tests/renderers/test_inkling.py
@@ -9,6 +9,7 @@
+from PIL import Image
@@ -265,6 +266,15 @@ def test_tool_response_name_from_message(self, inkling_tokenizer):
+    def test_image_pil_part(self, inkling_tokenizer):
+        """`image_pil` parts from `LLM.chat` render as an image marker, like
+        `image_url`."""
+        image = {"type": "image_pil", "image_pil": Image.new("RGB", (2, 2))}
diff -- vllm/renderers/inkling_encoding.py
@@ -98,9 +98,9 @@ def encode_text(self, text: str) -> list[int]: ...
-# OpenAI content-part type spellings that mean image / audio (rendering only
+# Content-part type spellings that mean image / audio (rendering only
-_IMAGE_PART_TYPES = frozenset({"image", "input_image", "image_url"})
+_IMAGE_PART_TYPES = frozenset({"image", "input_image", "image_url", "image_pil"})
```

- Extracted files (not manually reviewed):
  - tests: `tests/renderers/test_inkling.py` modified +19/-0
  - runtime: `vllm/renderers/inkling_encoding.py` modified +2/-2
- Risk and verification: The selected diff files include tests in `tests/renderers/test_inkling.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #70581 - [Model][Hardware] Inkling 2: enable FP8 (E4M3) KV cache on Ampere and Ada (SM80/SM86/SM89)

- Link: https://github.com/vllm-project/vllm/pull/70581
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/thinkingmachines/Inkling-2-Mini.yaml`, `tests/models/inkling2/test_attention.py`, `tests/models/inkling2/test_core_ops.py`, `vllm/models/inkling2/nvidia/attention.py`, `vllm/models/inkling2/nvidia/ops/attention_sm90.py` and 7 files; associated commits `43b5a7585b9f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +108/-25, 237 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling2/nvidia/ops/attention_sm90.py` modified +46/-10 (56 lines); hunks: -16,6 +16,7; -37,6 +38,7 @@ def _sigmoid(x):; symbols: _sigmoid, _load_fp8_kv, _rel_attention_kernel, rel_attention, touching `_sigmoid, _load_fp8_kv, _rel_attention_kernel`; `tests/models/inkling2/test_core_ops.py` modified +26/-0 (26 lines); hunks: -664,3 +664,29 @@ def test_sm12x_linear_large_batch_fallback():; symbols: test_sm12x_linear_large_batch_fallback, test_fp32_to_e4m3_sw_matches_pytorch, encode, touching `test_sm12x_linear_large_batch_fallback, test_fp32_to_e4m3_sw_matches_pytorch, encode`; `vllm/models/inkling2/nvidia/ops/sconv.py` modified +21/-1 (22 lines); hunks: -715,6 +715,21 @@ def _qr_rel_kernel(; -822,7 +837,9 @@ def _kv_conv_tile(; symbols: _qr_rel_kernel, _fp32_to_e4m3_sw, _kv_conv_tile, attention_prologue, touching `_qr_rel_kernel, _fp32_to_e4m3_sw, _kv_conv_tile`; `vllm/models/inkling2/speculator_config.py` modified +10/-10 (20 lines); hunks: -2,7 +2,6; -13,12 +12,13 @@ class Inkling2DSparkSpeculatorConfig(DSparkSpeculatorConfig):; symbols: Inkling2DSparkSpeculatorConfig, adapt_draft_model_config, apply_options, touching `Inkling2DSparkSpeculatorConfig, adapt_draft_model_config, apply_options`.
- Code diff details:
  - `vllm/models/inkling2/nvidia/ops/attention_sm90.py` modified +46/-10 (56 lines); hunks: -16,6 +16,7; -37,6 +38,7 @@ def _sigmoid(x):; symbols: _sigmoid, _load_fp8_kv, _rel_attention_kernel, rel_attention
  - `tests/models/inkling2/test_core_ops.py` modified +26/-0 (26 lines); hunks: -664,3 +664,29 @@ def test_sm12x_linear_large_batch_fallback():; symbols: test_sm12x_linear_large_batch_fallback, test_fp32_to_e4m3_sw_matches_pytorch, encode
  - `vllm/models/inkling2/nvidia/ops/sconv.py` modified +21/-1 (22 lines); hunks: -715,6 +715,21 @@ def _qr_rel_kernel(; -822,7 +837,9 @@ def _kv_conv_tile(; symbols: _qr_rel_kernel, _fp32_to_e4m3_sw, _kv_conv_tile, attention_prologue
  - `vllm/models/inkling2/speculator_config.py` modified +10/-10 (20 lines); hunks: -2,7 +2,6; -13,12 +12,13 @@ class Inkling2DSparkSpeculatorConfig(DSparkSpeculatorConfig):; symbols: Inkling2DSparkSpeculatorConfig, adapt_draft_model_config, apply_options
  - `recipes/models/thinkingmachines/Inkling-2-Mini.yaml` modified +3/-3 (6 lines); hunks: -5,7 +5,7 @@ meta:; -125,8 +125,8 @@ guide: |
- Key code excerpts:

```diff
diff -- vllm/models/inkling2/nvidia/ops/attention_sm90.py
@@ -16,6 +16,7 @@
+from vllm.platforms import current_platform
@@ -37,6 +38,7 @@ def _sigmoid(x):
+    # A uint8 cache (no native E4M3 cvt, SM8x) decodes at 2^-8 scale.
@@ -45,14 +47,35 @@ def _load_fp8_kv(ptr, offsets, mask, dtype: tl.constexpr, D: tl.constexpr):
-    lo, hi = tl.inline_asm_elementwise(
-        "{ .reg .b32 pair; cvt.rn.f16x2.e4m3x2 pair, $2; mov.b32 {$0, $1}, pair; }",
diff -- tests/models/inkling2/test_core_ops.py
@@ -664,3 +664,29 @@ def test_sm12x_linear_large_batch_fallback():
+def test_fp32_to_e4m3_sw_matches_pytorch():
+    from vllm.models.inkling2.nvidia.ops.sconv import _fp32_to_e4m3_sw
+    from vllm.triton_utils import tl, triton
+    @triton.jit
+    def encode(src, dst, n, BLOCK: tl.constexpr):
+        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
diff -- vllm/models/inkling2/nvidia/ops/sconv.py
@@ -715,6 +715,21 @@ def _qr_rel_kernel(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling2/nvidia/ops/attention_sm90.py` modified +46/-10; `vllm/models/inkling2/nvidia/ops/sconv.py` modified +21/-1; `vllm/models/inkling2/speculator_config.py` modified +10/-10; `vllm/models/inkling2/nvidia/attention.py` modified +2/-0
  - tests: `tests/models/inkling2/test_core_ops.py` modified +26/-0; `tests/models/inkling2/test_attention.py` modified +0/-1
  - docs: `recipes/models/thinkingmachines/Inkling-2-Mini.yaml` modified +3/-3
- Risk and verification: The selected diff files include tests in `tests/models/inkling2/test_core_ops.py`, `tests/models/inkling2/test_attention.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #70342 - [Model] Inkling2: support batch-sharded sampling

- Link: https://github.com/vllm-project/vllm/pull/70342
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/thinkingmachines/Inkling-2-Small.yaml`, `vllm/models/inkling2/nvidia/model.py`; associated commits `b85d60658175`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +46/-2, 108 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling2/nvidia/model.py` modified +3/-0 (3 lines); hunks: -752,6 +752,9 @@ def forward(; symbols: forward, compute_logits, compute_logits_local, load_weights, touching `forward, compute_logits, compute_logits_local`; `recipes/models/thinkingmachines/Inkling-2-Small.yaml` modified +2/-0 (2 lines); hunks: -90,6 +90,7 @@ strategy_overrides:; -98,6 +99,7 @@ strategy_overrides:.
- Code diff details:
  - `vllm/models/inkling2/nvidia/model.py` modified +3/-0 (3 lines); hunks: -752,6 +752,9 @@ def forward(; symbols: forward, compute_logits, compute_logits_local, load_weights
  - `recipes/models/thinkingmachines/Inkling-2-Small.yaml` modified +2/-0 (2 lines); hunks: -90,6 +90,7 @@ strategy_overrides:; -98,6 +99,7 @@ strategy_overrides:
- Key code excerpts:

```diff
diff -- vllm/models/inkling2/nvidia/model.py
@@ -752,6 +752,9 @@ def forward(
+    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
+        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)
diff -- recipes/models/thinkingmachines/Inkling-2-Small.yaml
@@ -90,6 +90,7 @@ strategy_overrides:
+          - "--enable-batch-sharded-sampling"
@@ -98,6 +99,7 @@ strategy_overrides:
+          - "--enable-batch-sharded-sampling"
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling2/nvidia/model.py` modified +3/-0
  - docs: `recipes/models/thinkingmachines/Inkling-2-Small.yaml` modified +2/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/inkling2/nvidia/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #70200 - [Bugfix][Model] Inkling 2: observe every mbarrier phase in SM100 decode attention

- Link: https://github.com/vllm-project/vllm/pull/70200
- Status/date: merged / 2026-12-01
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/inkling2/nvidia/ops/attention.py`; associated commits `c98998bb4eaf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +8/-5, 29 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling2/nvidia/ops/attention.py` modified +8/-5 (13 lines); hunks: -699,8 +699,10 @@ def _verify_mma(; -823,11 +825,12 @@ def _verify_softmax(; symbols: _verify_mma, _verify_softmax, touching `_verify_mma, _verify_softmax`.
- Code diff details:
  - `vllm/models/inkling2/nvidia/ops/attention.py` modified +8/-5 (13 lines); hunks: -699,8 +699,10 @@ def _verify_mma(; -823,11 +825,12 @@ def _verify_softmax(; symbols: _verify_mma, _verify_softmax
- Key code excerpts:

```diff
diff -- vllm/models/inkling2/nvidia/ops/attention.py
@@ -699,8 +699,10 @@ def _verify_mma(
+                mbarrier_preds=[j + STAGES < num_iters, i < num_iters],
-    _bw.tcgen05_commit(o_final)
+    if num_iters > 0:
+        _bw.tcgen05_commit(o_final)
@@ -823,11 +825,12 @@ def _verify_softmax(
-        if i > 0 and gl.min(alpha, 0) < 1.0:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling2/nvidia/ops/attention.py` modified +8/-5
- Risk and verification: Runtime changes concentrate in `vllm/models/inkling2/nvidia/ops/attention.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #71266 - [XPU][UT] Skip CUDA-only Inkling2 MNNVL allreduce tests on non-CUDA platforms

- Link: https://github.com/vllm-project/vllm/pull/71266
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/inkling2/test_allreduce.py`; associated commits `195ab85f2e49`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +2/-0, 9 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/inkling2/test_allreduce.py` modified +2/-0 (2 lines); hunks: -12,6 +12,8.
- Code diff details:
  - `tests/models/inkling2/test_allreduce.py` modified +2/-0 (2 lines); hunks: -12,6 +12,8
- Key code excerpts:

```diff
diff -- tests/models/inkling2/test_allreduce.py
@@ -12,6 +12,8 @@
+pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/inkling2/test_allreduce.py` modified +2/-0
- Risk and verification: The selected diff files include tests in `tests/models/inkling2/test_allreduce.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #71190 - [Inkling2] Warn when sharing KV across loop passes

- Status/date: merged / 2026-12-03T13:00:16Z
- Manual diff review of all 2 changed files, +94/−7, 232 diff lines. [Upstream PR](https://github.com/vllm-project/vllm/pull/71190)

In multi-pass Inkling 2, sharing KV across loop passes can make prompt logprobs depend on prefill chunk boundaries or prefix-cache hits. This matters when comparing numerical results across serving runs.

Inkling2LoopModel validates the loop configuration and emits one startup warning when cache sharing and multiple passes are both enabled. The warning identifies loop_share_cache=False as the per-pass KV setting. The change is in the NVIDIA implementation. [Source at the reviewed revision](https://github.com/vllm-project/vllm/blob/486a9b171d0e956e25d4883b3dcd9e4a6f92fa1e/vllm/models/inkling2/nvidia/loop.py#L151)

```python
if config.loop_share_cache and config.num_loop_passes > 1:
```

The second changed file is tests/models/inkling2/test_model.py. test_loop_shared_cache_warning checks the warning with separate scheduler budgets and with chunked prefill disabled, plus the single-pass and separate-cache controls. Trace comparison should record loop_num_passes, loop_share_cache, chunking and cache hits.

### PR #67685 - [ROCm][Model] Add Inkling 2 Small support on ROCm

- Link: https://github.com/vllm-project/vllm/pull/67685
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/thinkingmachines/Inkling-2-Small-MXFP8.yaml`, `tests/models/inkling2/test_allreduce.py`, `tests/models/inkling2/test_attention.py`, `tests/models/inkling2/test_core_ops.py`, `tests/models/inkling2/test_dspark.py` and 28 files; associated commits `663027d9d971`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 34 files, +7134/-195, 8105 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling2/amd/ops/sconv.py` added +889/-0 (889 lines); hunks: -0,0 +1,889; symbols: _cached_taps, _cached_tap, _tap_sum, _conv, touching `_cached_taps, _cached_tap, _tap_sum`; `vllm/models/inkling2/amd/ops/moe.py` added +771/-0 (771 lines); hunks: -0,0 +1,771; symbols: _sum8, _selection_keys, _key_values, _log_sigmoid, touching `_sum8, _selection_keys, _key_values`; `vllm/models/inkling2/amd/ops/attention.py` added +716/-0 (716 lines); hunks: -0,0 +1,716; symbols: _rel_attention_kernel, rel_attention, gated_rel_attention, max_split_query_len, touching `_rel_attention_kernel, rel_attention, gated_rel_attention`; `vllm/models/inkling2/amd/model.py` added +593/-0 (593 lines); hunks: -0,0 +1,593; symbols: Inkling2RMSNorm, __init__, _load, forward, touching `Inkling2RMSNorm, __init__, _load`.
- Code diff details:
  - `vllm/models/inkling2/amd/ops/sconv.py` added +889/-0 (889 lines); hunks: -0,0 +1,889; symbols: _cached_taps, _cached_tap, _tap_sum, _conv
  - `vllm/models/inkling2/amd/ops/moe.py` added +771/-0 (771 lines); hunks: -0,0 +1,771; symbols: _sum8, _selection_keys, _key_values, _log_sigmoid
  - `vllm/models/inkling2/amd/ops/attention.py` added +716/-0 (716 lines); hunks: -0,0 +1,716; symbols: _rel_attention_kernel, rel_attention, gated_rel_attention, max_split_query_len
  - `vllm/models/inkling2/amd/model.py` added +593/-0 (593 lines); hunks: -0,0 +1,593; symbols: Inkling2RMSNorm, __init__, _load, forward
  - `vllm/models/inkling2/amd/dspark.py` added +546/-0 (546 lines); hunks: -0,0 +1,546; symbols: _RMSNorm, __init__, forward, all_reduce_add_rmsnorm
- Key code excerpts:

```diff
diff -- vllm/models/inkling2/amd/ops/sconv.py
@@ -0,0 +1,889 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Inkling2 short convolution over a paged sliding-window conv-state cache.
+The cache (`[num_blocks, H, N, D]`, see `InklingConvState` in
+`vllm/models/inkling2/amd/sconv.py`) stores each stream's conv input at every
+absolute position. Per token, one launch writes the current input to its slot
diff -- vllm/models/inkling2/amd/ops/moe.py
@@ -0,0 +1,771 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Inkling2 MoE kernels: top-k gate, the tile-padded expert row layout of the
+expert GEMMs (`triton_bmm`) with the activations quantized to MXFP8 into it,
+and the top-k combine.
+"""
diff -- vllm/models/inkling2/amd/ops/attention.py
@@ -0,0 +1,716 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling2/amd/ops/sconv.py` added +889/-0; `vllm/models/inkling2/amd/ops/moe.py` added +771/-0; `vllm/models/inkling2/amd/ops/attention.py` added +716/-0; `vllm/models/inkling2/amd/model.py` added +593/-0; `vllm/models/inkling2/amd/dspark.py` added +546/-0; `vllm/models/inkling2/amd/attention.py` added +467/-0
  - tests: `tests/models/inkling2/test_attention.py` modified +413/-23
- Risk and verification: The selected diff files include tests in `tests/models/inkling2/test_attention.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #71920 - [Perf][Inkling2] Use head-tail block distribution and _tanh_approx in _blend_rms_norm_kernel (2-3% E2E gains on Inkling2 Mini on B200)

- Link: https://github.com/vllm-project/vllm/pull/71920
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/inkling2/nvidia/ops/loop.py`; associated commits `f07ca06331e1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +40/-16, 88 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling2/nvidia/ops/loop.py` modified +40/-16 (56 lines); hunks: -10,6 +10,7; -62,6 +63,15 @@ def pair_rms_norm(dest: torch.Tensor, message: torch.Tensor)...; symbols: pair_rms_norm, _blend, _blend_rms_norm_kernel, blend_rms_norm, touching `pair_rms_norm, _blend, _blend_rms_norm_kernel`.
- Code diff details:
  - `vllm/models/inkling2/nvidia/ops/loop.py` modified +40/-16 (56 lines); hunks: -10,6 +10,7; -62,6 +63,15 @@ def pair_rms_norm(dest: torch.Tensor, message: torch.Tensor)...; symbols: pair_rms_norm, _blend, _blend_rms_norm_kernel, blend_rms_norm
- Key code excerpts:

```diff
diff -- vllm/models/inkling2/nvidia/ops/loop.py
@@ -10,6 +10,7 @@
+import vllm.envs as envs
@@ -62,6 +63,15 @@ def pair_rms_norm(dest: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
+@triton.jit
+def _blend(Dest, Message, GainForget, cols, D: tl.constexpr):
+    mask = cols < D
+    gain = tldevice.tanh(tl.load(GainForget + cols, mask, other=0))
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling2/nvidia/ops/loop.py` modified +40/-16
- Risk and verification: Runtime changes concentrate in `vllm/models/inkling2/nvidia/ops/loop.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #73038 - [Rust Frontend] Write the Inkling soft media placeholders in the native renderer

- Link: https://github.com/vllm-project/vllm/pull/73038
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/chat/src/renderer/inkling/fixtures/text_audio_output.txt`, `rust/src/chat/src/renderer/inkling/fixtures/text_image_output.txt`, `rust/src/chat/src/renderer/inkling/fixtures/tool_media_output.txt`, `rust/src/chat/src/renderer/inkling/mod.rs`, `rust/src/chat/src/renderer/inkling/tests.rs`; associated commits `292b0be48cbe`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +152/-28, 303 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/chat/src/renderer/inkling/mod.rs` modified +33/-11 (44 lines); hunks: -38,6 +38,11 @@ const CONTENT_XML: &str = " ";; -65,6 +70,8 @@ struct InklingSpecialTokenIds {; `rust/src/chat/src/renderer/inkling/tests.rs` modified +12/-5 (17 lines); hunks: -13,9 +13,10 @@ use crate::EffortValue;; -59,6 +60,8 @@ impl Tokenizer for FixtureTokenizer {; `rust/src/chat/src/renderer/inkling/fixtures/text_audio_output.txt` modified +1/-1 (2 lines); hunks: -1 +1; `rust/src/chat/src/renderer/inkling/fixtures/text_image_output.txt` modified +1/-1 (2 lines); hunks: -1 +1.
- Code diff details:
  - `rust/src/chat/src/renderer/inkling/mod.rs` modified +33/-11 (44 lines); hunks: -38,6 +38,11 @@ const CONTENT_XML: &str = " ";; -65,6 +70,8 @@ struct InklingSpecialTokenIds {
  - `rust/src/chat/src/renderer/inkling/tests.rs` modified +12/-5 (17 lines); hunks: -13,9 +13,10 @@ use crate::EffortValue;; -59,6 +60,8 @@ impl Tokenizer for FixtureTokenizer {
  - `rust/src/chat/src/renderer/inkling/fixtures/text_audio_output.txt` modified +1/-1 (2 lines); hunks: -1 +1
  - `rust/src/chat/src/renderer/inkling/fixtures/text_image_output.txt` modified +1/-1 (2 lines); hunks: -1 +1
  - `rust/src/chat/src/renderer/inkling/fixtures/tool_media_output.txt` modified +1/-1 (2 lines); hunks: -1 +1
- Key code excerpts:

```diff
diff -- rust/src/chat/src/renderer/inkling/mod.rs
@@ -38,6 +38,11 @@ const CONTENT_XML: &str = "<|content_xml|>";
+/// Soft placeholders the Inkling checkpoint template writes after the image
+/// and audio markers. The Inkling multimodal spec expands them, keeping the
+/// marker as a structural prefix.
+const IMAGE_SOFT_PLACEHOLDER: &str = "<|unused_200054|>";
+const AUDIO_SOFT_PLACEHOLDER: &str = "<|unused_200053|>";
@@ -65,6 +70,8 @@ struct InklingSpecialTokenIds {
diff -- rust/src/chat/src/renderer/inkling/tests.rs
@@ -13,9 +13,10 @@ use crate::EffortValue;
-    AUDIO_END, CONTENT_AUDIO_INPUT, CONTENT_IMAGE, CONTENT_INVOKE_TOOL_JSON, CONTENT_TEXT,
-    CONTENT_THINKING, CONTENT_XML, END_MESSAGE, InklingChatRenderer, MESSAGE_MODEL, MESSAGE_SYSTEM,
-    MESSAGE_TOOL, MESSAGE_USER,
+    AUDIO_END, AUDIO_SOFT_PLACEHOLDER, CONTENT_AUDIO_INPUT, CONTENT_IMAGE,
+    CONTENT_INVOKE_TOOL_JSON, CONTENT_TEXT, CONTENT_THINKING, CONTENT_XML, END_MESSAGE,
+    IMAGE_SOFT_PLACEHOLDER, InklingChatRenderer, MESSAGE_MODEL, MESSAGE_SYSTEM, MESSAGE_TOOL,
diff -- rust/src/chat/src/renderer/inkling/fixtures/text_audio_output.txt
@@ -1 +1 @@
```

- Extracted files (not manually reviewed):
  - other: `rust/src/chat/src/renderer/inkling/mod.rs` modified +33/-11; `rust/src/chat/src/renderer/inkling/tests.rs` modified +12/-5; `rust/src/chat/src/renderer/inkling/fixtures/text_audio_output.txt` modified +1/-1; `rust/src/chat/src/renderer/inkling/fixtures/text_image_output.txt` modified +1/-1; `rust/src/chat/src/renderer/inkling/fixtures/tool_media_output.txt` modified +1/-1
  - runtime: `rust/src/chat/src/multimodal/audio.rs` modified +104/-9
- Risk and verification: Runtime changes concentrate in `rust/src/chat/src/multimodal/audio.rs`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #73186 - [Model] Inkling 2: make weight updates reload directly

- Link: https://github.com/vllm-project/vllm/pull/73186
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/inkling2/test_moe.py`, `vllm/models/inkling2/amd/model.py`, `vllm/models/inkling2/amd/vision.py`, `vllm/models/inkling2/nvidia/attention.py`, `vllm/models/inkling2/nvidia/model.py` and 7 files; associated commits `a234281b5030`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +84/-45, 282 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/inkling2/test_moe.py` modified +51/-3 (54 lines); hunks: -656,12 +656,58 @@ def test_moe_layer_matches_reference(dist_init, fmt: str,...; -677,8 +723,10 @@ def test_humming_nvfp4_preserves_quantized_experts(dist_ini...; symbols: test_moe_layer_matches_reference, test_humming_experts_reload_in_place, kernel_tensors, test_humming_nvfp4_preserves_quantized_experts, touching `test_moe_layer_matches_reference, test_humming_experts_reload_in_place, kernel_tensors`; `vllm/models/inkling2/nvidia/moe.py` modified +21/-8 (29 lines); hunks: -22,7 +22,11; -210,23 +214,32 @@ def process_weights_after_loading(self) -> None:; symbols: process_weights_after_loading, plan, touching `process_weights_after_loading, plan`; `vllm/models/inkling2/amd/model.py` modified +1/-11 (12 lines); hunks: -8,7 +8,6; -537,7 +536,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: load_weights, touching `load_weights`; `vllm/models/inkling2/nvidia/model.py` modified +1/-11 (12 lines); hunks: -10,7 +10,6; -765,7 +764,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: load_weights, touching `load_weights`.
- Code diff details:
  - `tests/models/inkling2/test_moe.py` modified +51/-3 (54 lines); hunks: -656,12 +656,58 @@ def test_moe_layer_matches_reference(dist_init, fmt: str,...; -677,8 +723,10 @@ def test_humming_nvfp4_preserves_quantized_experts(dist_ini...; symbols: test_moe_layer_matches_reference, test_humming_experts_reload_in_place, kernel_tensors, test_humming_nvfp4_preserves_quantized_experts
  - `vllm/models/inkling2/nvidia/moe.py` modified +21/-8 (29 lines); hunks: -22,7 +22,11; -210,23 +214,32 @@ def process_weights_after_loading(self) -> None:; symbols: process_weights_after_loading, plan
  - `vllm/models/inkling2/amd/model.py` modified +1/-11 (12 lines); hunks: -8,7 +8,6; -537,7 +536,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: load_weights
  - `vllm/models/inkling2/nvidia/model.py` modified +1/-11 (12 lines); hunks: -10,7 +10,6; -765,7 +764,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: load_weights
  - `vllm/models/inkling2/nvidia/attention.py` modified +6/-2 (8 lines); hunks: -23,7 +23,7; -310,7 +310,11 @@ def __init__(; symbols: __init__, process_weights_after_loading, get_attn_backend
- Key code excerpts:

```diff
diff -- tests/models/inkling2/test_moe.py
@@ -656,12 +656,58 @@ def test_moe_layer_matches_reference(dist_init, fmt: str, tokens: int):
+@pytest.mark.skipif(
+    _is_rocm or current_platform.is_device_capability_family(120),
+    reason="Hopper Humming experts",
+)
+@pytest.mark.parametrize("fmt", FORMATS)
+def test_humming_experts_reload_in_place(dist_init, monkeypatch, fmt: str):
diff -- vllm/models/inkling2/nvidia/moe.py
@@ -22,7 +22,11 @@
-from vllm.model_executor.utils import set_weight_attrs
+from vllm.model_executor.utils import (
+    refill_derived,
+    replace_parameter,
+    set_weight_attrs,
+)
diff -- vllm/models/inkling2/amd/model.py
@@ -8,7 +8,6 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/inkling2/test_moe.py` modified +51/-3
  - runtime: `vllm/models/inkling2/nvidia/moe.py` modified +21/-8; `vllm/models/inkling2/amd/model.py` modified +1/-11; `vllm/models/inkling2/nvidia/model.py` modified +1/-11; `vllm/models/inkling2/nvidia/attention.py` modified +6/-2; `vllm/models/inkling2/amd/vision.py` modified +2/-5; `vllm/models/inkling2/nvidia/vision.py` modified +2/-5
- Risk and verification: The selected diff files include tests in `tests/models/inkling2/test_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #70473 - [Bugfix][Inkling2] Defer same-step prefix hits on short-conv state

- Link: https://github.com/vllm-project/vllm/pull/70473
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/inkling/amd/sconv_swa_attn.py`, `vllm/models/inkling/nvidia/sconv_swa_attn.py`; associated commits `974bded893a9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +379/-3, 462 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling/amd/sconv_swa_attn.py` modified +4/-1 (5 lines); hunks: -198,6 +198,9 @@ def get_kv_cache_config(self, vllm_config: VllmConfig) -> KV...; symbols: get_kv_cache_config, touching `get_kv_cache_config`; `vllm/models/inkling/nvidia/sconv_swa_attn.py` modified +4/-1 (5 lines); hunks: -203,6 +203,9 @@ def get_kv_cache_config(self, vllm_config: VllmConfig) -> KV...; symbols: get_kv_cache_config, touching `get_kv_cache_config`.
- Code diff details:
  - `vllm/models/inkling/amd/sconv_swa_attn.py` modified +4/-1 (5 lines); hunks: -198,6 +198,9 @@ def get_kv_cache_config(self, vllm_config: VllmConfig) -> KV...; symbols: get_kv_cache_config
  - `vllm/models/inkling/nvidia/sconv_swa_attn.py` modified +4/-1 (5 lines); hunks: -203,6 +203,9 @@ def get_kv_cache_config(self, vllm_config: VllmConfig) -> KV...; symbols: get_kv_cache_config
- Key code excerpts:

```diff
diff -- vllm/models/inkling/amd/sconv_swa_attn.py
@@ -198,6 +198,9 @@ def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
+        # One launch writes the current tokens' conv inputs and reads the
+        # earlier ones (see `ops/sconv.py`): no hits on blocks other requests
+        # fill in the same step.
-            spec, sliding_window=self.sliding_window
+            spec, sliding_window=self.sliding_window, same_step_hits=False
diff -- vllm/models/inkling/nvidia/sconv_swa_attn.py
@@ -203,6 +203,9 @@ def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
+        # One launch writes the current tokens' conv inputs and reads the
+        # earlier ones (see `ops/sconv.py`): no hits on blocks other requests
+        # fill in the same step.
-            spec, sliding_window=self.sliding_window
+            spec, sliding_window=self.sliding_window, same_step_hits=False
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling/amd/sconv_swa_attn.py` modified +4/-1; `vllm/models/inkling/nvidia/sconv_swa_attn.py` modified +4/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/inkling/amd/sconv_swa_attn.py`, `vllm/models/inkling/nvidia/sconv_swa_attn.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #70848 - [ROCm][Model] Inkling 2 mini

- Link: https://github.com/vllm-project/vllm/pull/70848
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/inkling2/test_attention.py`, `tests/models/inkling2/test_core_ops.py`, `tests/models/inkling2/test_dspark.py`, `tests/models/inkling2/test_model.py`, `tests/models/inkling2/test_moe.py` and 20 files; associated commits `0b77a0f7d29c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 22 files, +2324/-318, 3693 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/inkling2/amd/ops/nvfp4_bmm.py` added +462/-0 (462 lines); hunks: -0,0 +1,462; symbols: _e2m1_to_fp16, _e2m1_to_fp32_scaled, _dequant, _dequant_mxfp8, touching `_e2m1_to_fp16, _e2m1_to_fp32_scaled, _dequant`; `tests/models/inkling2/test_moe.py` modified +341/-91 (432 lines); hunks: -11,15 +11,19; -33,7 +37,6; symbols: random_mxfp8, test_nvfp4_quantize_picks_better_of_four_and_six, _unswizzled_scales, test_situ_quantize_matches_separate_quantization, touching `random_mxfp8, test_nvfp4_quantize_picks_better_of_four_and_six, _unswizzled_scales`; `vllm/models/inkling2/amd/loop.py` added +363/-0 (363 lines); hunks: -0,0 +1,363; symbols: Inkling2MessageController, __init__, forward, Inkling2LoopDecoderLayer, touching `Inkling2MessageController, __init__, forward`; `vllm/models/inkling2/amd/moe.py` modified +224/-14 (238 lines); hunks: -1,29 +1,146; -49,8 +166,12 @@ def __init__(self, config) -> None:; symbols: _expert_quant_spec, _bf16_activations, Inkling2Gate, __init__, touching `_expert_quant_spec, _bf16_activations, Inkling2Gate`.
- Code diff details:
  - `vllm/models/inkling2/amd/ops/nvfp4_bmm.py` added +462/-0 (462 lines); hunks: -0,0 +1,462; symbols: _e2m1_to_fp16, _e2m1_to_fp32_scaled, _dequant, _dequant_mxfp8
  - `tests/models/inkling2/test_moe.py` modified +341/-91 (432 lines); hunks: -11,15 +11,19; -33,7 +37,6; symbols: random_mxfp8, test_nvfp4_quantize_picks_better_of_four_and_six, _unswizzled_scales, test_situ_quantize_matches_separate_quantization
  - `vllm/models/inkling2/amd/loop.py` added +363/-0 (363 lines); hunks: -0,0 +1,363; symbols: Inkling2MessageController, __init__, forward, Inkling2LoopDecoderLayer
  - `vllm/models/inkling2/amd/moe.py` modified +224/-14 (238 lines); hunks: -1,29 +1,146; -49,8 +166,12 @@ def __init__(self, config) -> None:; symbols: _expert_quant_spec, _bf16_activations, Inkling2Gate, __init__
  - `tests/models/inkling2/test_model.py` modified +172/-33 (205 lines); hunks: -21,15 +21,19; -72,28 +76,35; symbols: _mixed_quant_config, _write_model, _tiny_looped_llm, _prompt_logprobs
- Key code excerpts:

```diff
diff -- vllm/models/inkling2/amd/ops/nvfp4_bmm.py
@@ -0,0 +1,462 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""NVFP4 expert GEMMs for GPUs without NVFP4 MMA (RDNA4), and expert GEMMs
+of bf16 activations (W4A16 / W8A16).
+The NVFP4 values of both operands (e2m1, with an e4m3 scale per 16 values)
+are decoded to fp16 and multiplied with fp32 accumulation, then each output
diff -- tests/models/inkling2/test_moe.py
@@ -11,15 +11,19 @@
+_cuda_sm12x = (
+    current_platform.is_cuda() and current_platform.is_device_capability_family(120)
+)
-    or current_platform.is_device_capability_family(120)
+    or _cuda_sm12x
-        "Inkling2 MoE requires Hopper, Blackwell, gfx942 or gfx950",
diff -- vllm/models/inkling2/amd/loop.py
@@ -0,0 +1,363 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/inkling2/amd/ops/nvfp4_bmm.py` added +462/-0; `vllm/models/inkling2/amd/loop.py` added +363/-0; `vllm/models/inkling2/amd/moe.py` modified +224/-14; `vllm/models/inkling2/amd/ops/nvfp4.py` added +193/-0; `vllm/models/inkling2/amd/ops/activation.py` modified +126/-27; `vllm/models/inkling2/amd/attention.py` modified +104/-26
  - tests: `tests/models/inkling2/test_moe.py` modified +341/-91; `tests/models/inkling2/test_model.py` modified +172/-33
- Risk and verification: The selected diff files include tests in `tests/models/inkling2/test_moe.py`, `tests/models/inkling2/test_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #71803 - [Perf][Model] Inkling 2: add the vision linear bias in the SM12x K-group kernels

- Link: https://github.com/vllm-project/vllm/pull/71803
- Status/date: merged / 2026-12-12
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/inkling2/test_moe.py`, `vllm/models/inkling2/nvidia/ops/linear.py`, `vllm/models/inkling2/nvidia/vision.py`; associated commits `80cb7043f6e1`
- Generated inventory (not a manual audit): GitHub files API, 3 files, +58/-19, 196 patch lines available.

- `vllm/models/inkling2/nvidia/ops/linear.py` modified +42/-15 (57 lines); hunks: -40,6 +40,15 @@ def linear(; -54,6 +63,7 @@ def _k_group_tile(; symbols: linear, _unfused, _k_group_tile
- `tests/models/inkling2/test_moe.py` modified +15/-0 (15 lines); hunks: -547,6 +547,21 @@ def test_linear_k_groups_fp32(tokens: int, hidden: int):; symbols: test_linear_k_groups_fp32, test_linear_k_groups_bias, _moe_reference
- `vllm/models/inkling2/nvidia/vision.py` modified +1/-4 (5 lines); hunks: -36,10 +36,7; symbols: _SM120Linear, forward, _linear

```diff
diff -- vllm/models/inkling2/nvidia/ops/linear.py
@@ -40,6 +40,15 @@ def linear(
+@triton.jit
+def _unfused(acc):
+    # Adding to a tl.dot result folds the addend into its MMA, which changes
+    # the rounding order; this keeps the add separate.
+    return tl.inline_asm_elementwise(
+        "mov.b32 $0, $1;", "=f,f", [acc], dtype=tl.float32, is_pure=True, pack=1
diff -- tests/models/inkling2/test_moe.py
@@ -547,6 +547,21 @@ def test_linear_k_groups_fp32(tokens: int, hidden: int):
+@pytest.mark.skipif(_is_rocm, reason="the ROCm linear_k_groups takes no bias")
+@pytest.mark.parametrize("tokens", [1, 33, 4000])
+@pytest.mark.parametrize("hidden", [64, 1152, 4608])
+def test_linear_k_groups_bias(tokens: int, hidden: int):
+    """The bias is added in fp32, before the output is rounded to bf16."""
+    from vllm.models.inkling2.nvidia.ops.linear import linear_k_groups
diff -- vllm/models/inkling2/nvidia/vision.py
@@ -36,10 +36,7 @@
```

### PR #74131 - [Bugfix][Model] Inkling 2: back test_bmm operands like production

- Link: https://github.com/vllm-project/vllm/pull/74131
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/inkling2/test_moe.py`; associated commits `641ff0456f4f`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +9/-3, 26 patch lines available.

- `tests/models/inkling2/test_moe.py` modified +9/-3 (12 lines); hunks: -344,16 +344,22 @@ def test_bmm_matches_dequantized_matmul(; symbols: test_bmm_matches_dequantized_matmul

```diff
diff -- tests/models/inkling2/test_moe.py
@@ -344,16 +344,22 @@ def test_bmm_matches_dequantized_matmul(
+        operands = [act, swizzle(act_scale), row_scale]
+            # Backed like production's operands (see test_gemm_operands_span_128kib).
+            operands = [
+                x
+                if x is None
+                else bmm_module.operand(*x.shape, dtype=x.dtype, device="cuda").copy_(x)
```

### PR #70799 - [Bugfix][Quantization] Respect explicit quantization methods on Inkling2 checkpoints

- Link: https://github.com/vllm-project/vllm/pull/70799
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/inkling2/test_model.py`, `vllm/models/inkling2/configs.py`, `vllm/models/inkling2/quant_config.py`; associated commits `90d05d961d47`
- Generated inventory (not a manual audit): GitHub files API, 5 files, +123/-30, 236 patch lines available.

- `tests/models/inkling2/test_model.py` modified +89/-11 (100 lines); hunks: -663,21 +663,87 @@ def test_piecewise_graphs_match_eager(tmp_path):; -686,11 +752,9 @@ def test_released_checkpoint_quant_config(tmp_path, quant_a...; symbols: test_piecewise_graphs_match_eager, _write_quant_companion, _make_model_config, test_quant_config_without_companion
- `vllm/models/inkling2/quant_config.py` modified +24/-17 (41 lines); hunks: -8,7 +8,7; -17,11 +17,33; symbols: load_inkling2_quant_config, Inkling2QuantConfig, __init__, get_config_filenames
- `vllm/models/inkling2/configs.py` modified +0/-1 (1 lines); hunks: -10,7 +10,6; symbols: Inkling2ModelConfig

```diff
diff -- tests/models/inkling2/test_model.py
@@ -663,21 +663,87 @@ def test_piecewise_graphs_match_eager(tmp_path):
+def _write_quant_companion(
+    tmp_path,
+    groups: list[dict[str, Any]] | None = None,
+    quant_method: str = "inkling2",
+) -> None:
+    companion = {
diff -- vllm/models/inkling2/quant_config.py
@@ -8,7 +8,7 @@
-from typing import Any
+from typing import TYPE_CHECKING, Any
@@ -17,11 +17,33 @@
-from vllm.models.inkling2.configs import INKLING2_ARCHITECTURES
+from vllm.transformers_utils.repo_utils import (
+    file_or_path_exists,
diff -- vllm/models/inkling2/configs.py
@@ -10,7 +10,6 @@
```

### PR #69444 - [Core][Inkling2] Back only readable conv history in the KV cache

- Link: https://github.com/vllm-project/vllm/pull/69444
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/inkling/test_qkvr_prep.py`, `tests/models/inkling2/test_allreduce.py`, `tests/models/inkling2/test_core_ops.py`, `tests/models/inkling2/test_model.py`, `vllm/models/inkling/nvidia/sconv_swa_attn.py` and 7 files; associated commits `47135483313f`
- Generated inventory (not a manual audit): GitHub files API, 9 files, +174/-6, 295 patch lines available.

- `tests/models/inkling2/test_core_ops.py` modified +65/-0 (65 lines); hunks: -430,6 +430,71 @@ def test_short_conv_chunked_matches_full_sequence(fused_res...; symbols: test_short_conv_chunked_matches_full_sequence, test_short_conv_and_conv_mix_skip_null_block_writes
- `tests/models/inkling2/test_model.py` modified +59/-0 (59 lines); hunks: -205,6 +205,65 @@ def test_tiny_looped_model_decode_matches_prefill(tmp_path,...; symbols: test_tiny_looped_model_decode_matches_prefill, test_short_conv_cache_policy, test_tiny_looped_model_shared_cache
- `tests/models/inkling2/test_allreduce.py` modified +23/-1 (24 lines); hunks: -76,6 +76,12 @@ def _worker(rank: int, world: int, dim: int, port: int, queue...; -142,6 +148,10 @@ def _worker(rank: int, world: int, dim: int, port: int, que...; symbols: _worker, _seq_parallel_worker
- `vllm/models/inkling/nvidia/sconv_swa_attn.py` modified +21/-1 (22 lines); hunks: -32,7 +32,10; -131,9 +134,11 @@ def __init__(; symbols: __init__, get_kv_cache_config
- `vllm/models/inkling2/nvidia/ops/sconv.py` modified +1/-1 (2 lines); hunks: -263,7 +263,7 @@ def _conv(; symbols: _conv
- `tests/models/inkling/test_qkvr_prep.py` modified +1/-0 (1 lines); hunks: -287,6 +287,7 @@ def test_short_conv_indexes_planner_enlarged_conv_blocks(mon...; symbols: test_short_conv_indexes_planner_enlarged_conv_blocks
- `vllm/models/inkling2/nvidia/model.py` modified +1/-0 (1 lines); hunks: -186,6 +186,7 @@ def __init__(; symbols: __init__

```diff
diff -- tests/models/inkling2/test_core_ops.py
@@ -430,6 +430,71 @@ def test_short_conv_chunked_matches_full_sequence(fused_residual, steps):
+@pytest.mark.skipif(
+    not current_platform.is_cuda(), reason="Sparse conv history is CUDA-only"
+)
+def test_short_conv_and_conv_mix_skip_null_block_writes():
+    """Interior block-0 slots still compute convolution and never write cache[0],
+    while subsequent chunks read the retained step tails."""
diff -- tests/models/inkling2/test_model.py
@@ -205,6 +205,65 @@ def test_tiny_looped_model_decode_matches_prefill(tmp_path, text_overrides):
+@pytest.mark.skipif(_is_rocm, reason="Sparse conv history is NVIDIA-only")
+@pytest.mark.parametrize(
+    ("ubatch_size", "enable_dbo", "enable_caching", "retention_interval", "sparse"),
+    [
+        (1, False, True, 0, True),
+        (2, False, True, 0, False),
diff -- tests/models/inkling2/test_allreduce.py
@@ -76,6 +76,12 @@ def _worker(rank: int, world: int, dim: int, port: int, queue) -> None:
```

### PR #73119 - [Bugfix][Inkling2] Rename SM107 expert GEMM kernel keys to the FlashI…

- Link: https://github.com/vllm-project/vllm/pull/73119
- Status/date: merged / 2026-12-20
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/inkling2/nvidia/ops/trtllm_bmm.py`; associated commits `140918cf399d`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +24/-24, 110 patch lines available.

- `vllm/models/inkling2/nvidia/ops/trtllm_bmm.py` modified +24/-24 (48 lines); hunks: -117,85 +117,85 @@ def configs(nvfp4: bool, tile_n: int) -> dict[str, tuple[i...; symbols: configs

```diff
diff -- vllm/models/inkling2/nvidia/ops/trtllm_bmm.py
@@ -117,85 +117,85 @@ def configs(nvfp4: bool, tile_n: int) -> dict[str, tuple[int, int]]:
-            "t128x8x512_s5_et128x8_m128x8x128_c1x1x1_rM_TN_transOut_schPd2x1x2x3_"
-            "biasFp32M_bN_rgTma_clmp_dynB_sm107a"
+            "t128x8x512_s5_et128x8_m128x8x128_c1x1x1_rM_TN_transO_schPd2x1x2x3_"
+            "bFp32M_bN_rgTma_clmp_dynB_sm107a"
-            "t128x16x512_s5_et128x16_m256x16x128_c2x1x1_rM_TN_transOut_schPd2x1x2x3_"
-            "biasFp32M_bN_rgTma_clmp_dynB_sm107a"
```

### PR #75723 - [Bugfix][Test] Inkling 2: compare the SM12x low-latency GEMM with a float32 reference at both shapes

- Link: https://github.com/vllm-project/vllm/pull/75723
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/inkling2/test_core_ops.py`; associated commits `895ce66e2920`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +4/-11, 22 patch lines available.

- `tests/models/inkling2/test_core_ops.py` modified +4/-11 (15 lines); hunks: -735,17 +735,10 @@ def run():; symbols: run, check

```diff
diff -- tests/models/inkling2/test_core_ops.py
@@ -735,17 +735,10 @@ def run():
-        if k == 2304:
-            # Match the existing tensor-core accumulation, including its
-            # rounding. Four rows select that path for the one-row reference.
-            inputs = x.repeat(4, 1) if tokens == 1 else x
-            reference = torch.mm(inputs, weight.t(), out_dtype=torch.float32)
-            reference = (reference[:tokens] + bias.float()).to(dtype)
```

### PR #70465 - [Perf][Inkling2] Use native MXFP8 for SM12x expert GEMMs

- Link: https://github.com/vllm-project/vllm/pull/70465
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/inkling2/test_moe.py`, `vllm/models/inkling2/nvidia/ops/moe_sm120.py`; associated commits `83ff6312c243`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +73/-55, 244 patch lines available.

- `tests/models/inkling2/test_moe.py` modified +62/-20 (82 lines); hunks: -2,13 +2,15; -292,21 +294,38 @@ def test_shuffle_rows_matches_flashinfer():; symbols: test_shuffle_rows_matches_flashinfer, test_bmm_matches_dequantized_matmul, linear, _random_moe_weights
- `vllm/models/inkling2/nvidia/ops/moe_sm120.py` modified +11/-35 (46 lines); hunks: -1,6 +1,6; -74,22 +74,6 @@ def _expert_gemm(; symbols: _expert_gemm, _dequant_e4m3, _expand_scales, _mxfp8_gemm

```diff
diff -- tests/models/inkling2/test_moe.py
@@ -2,13 +2,15 @@
+from itertools import product
+from vllm.models.inkling2.configs import Inkling2ModelConfig
@@ -292,21 +294,38 @@ def test_shuffle_rows_matches_flashinfer():
+requires_sm12x = pytest.mark.skipif(not _cuda_sm12x, reason="SM12x native MXFP8")
+# Row 65 exercises the second 64-row subtile of each Mini projection.
+MINI_MXFP8_CASES = [
diff -- vllm/models/inkling2/nvidia/ops/moe_sm120.py
@@ -1,6 +1,6 @@
-"""SM120/121 expert GEMMs with native NVFP4 MMA and dequantized MXFP8.
+"""SM120/121 expert GEMMs with block-scaled NVFP4 and MXFP8 operands.
@@ -74,22 +74,6 @@ def _expert_gemm(
-@triton.jit
-def _dequant_e4m3(values, exponents):
-    exponents = exponents.to(tl.uint32)
```

### PR #69767 - [Kernel][Perf] Inkling2: NVFP4 experts on SM90 DeepGEMM Mega MoE

- Link: https://github.com/vllm-project/vllm/pull/69767
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/inkling2/test_mega_moe.py`, `vllm/models/inkling2/nvidia/model.py`, `vllm/models/inkling2/nvidia/moe.py`, `vllm/models/inkling2/nvidia/ops/moe_sm90_mega.py`; associated commits `d95444f7220a`
- Generated inventory (not a manual audit): GitHub files API, 12 files, +596/-37, 944 patch lines available.

- `tests/models/inkling2/test_mega_moe.py` added +287/-0 (287 lines); hunks: -0,0 +1,287; symbols: checkpoint_path, _open_checkpoint, checkpoint, _layer
- `vllm/models/inkling2/nvidia/ops/moe_sm90_mega.py` added +94/-0 (94 lines); hunks: -0,0 +1,94; symbols: _singleton_group, mega_rank_group, Inkling2MegaMoEExperts, __init__
- `vllm/models/inkling2/nvidia/moe.py` modified +69/-15 (84 lines); hunks: -7,6 +7,7; -35,6 +36,7; symbols: __init__, Inkling2Experts
- `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py` modified +30/-7 (37 lines); hunks: -23,6 +23,7; -219,6 +220,17 @@ def uses_nvfp4_api(self) -> bool:; symbols: uses_nvfp4_api, check_deep_gemm_mega_moe_supported, __init__, _group
- `vllm/models/inkling2/nvidia/model.py` modified +3/-1 (4 lines); hunks: -210,7 +210,9 @@ def __init__(; symbols: __init__
- `tests/kernels/moe/test_deep_gemm_mega_moe.py` modified +58/-0 (58 lines); hunks: -19,6 +19,7; -2095,3 +2096,60 @@ def shards(w13_ckpt, w2_ckpt):; symbols: shards, test_deep_gemm_mega_moe_nvfp4_sm90_matches_reference, checkpoint

```diff
diff -- tests/models/inkling2/test_mega_moe.py
@@ -0,0 +1,287 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Inkling2 NVFP4 experts on SM90 DeepGEMM MegaMoE vs. Humming."""
+import contextlib
+import json
+import os
diff -- vllm/models/inkling2/nvidia/ops/moe_sm90_mega.py
@@ -0,0 +1,94 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Inkling2 NVFP4 routed experts on Hopper as one DeepGEMM MegaMoE launch."""
+import functools
+import torch
+from vllm.config import VllmConfig
diff -- vllm/models/inkling2/nvidia/moe.py
@@ -7,6 +7,7 @@
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
