# vLLM GLM-5 Series Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `benchmarks/attention_benchmarks/configs/mla_sparse_masked_mha_vs_mqa_glm5.yaml` | [#53785](https://github.com/vllm-project/vllm/pull/53785) |
| `benchmarks/kernels/benchmark_glm5next_kda_prefill_conv.py` | [#66884](https://github.com/vllm-project/vllm/pull/66884) |
| `recipes/models/zai-org/GLM-5.1.yaml` | [#65968](https://github.com/vllm-project/vllm/pull/65968) |
| `recipes/models/zai-org/GLM-5.2.yaml` | no retained PR matched this path |
| `recipes/models/zai-org/GLM-5.3-Flash.yaml` | [#62424](https://github.com/vllm-project/vllm/pull/62424), [#63102](https://github.com/vllm-project/vllm/pull/63102), [#66812](https://github.com/vllm-project/vllm/pull/66812), [#66884](https://github.com/vllm-project/vllm/pull/66884), [#69443](https://github.com/vllm-project/vllm/pull/69443) |
| `recipes/models/zai-org/GLM-5.3.yaml` | [#62424](https://github.com/vllm-project/vllm/pull/62424), [#74011](https://github.com/vllm-project/vllm/pull/74011), [#75046](https://github.com/vllm-project/vllm/pull/75046), [#76688](https://github.com/vllm-project/vllm/pull/76688) |
| `recipes/models/zai-org/GLM-5.4.yaml` | [#77221](https://github.com/vllm-project/vllm/pull/77221), [#77384](https://github.com/vllm-project/vllm/pull/77384), [#77418](https://github.com/vllm-project/vllm/pull/77418), [#77499](https://github.com/vllm-project/vllm/pull/77499) |
| `recipes/models/zai-org/GLM-5.yaml` | [#65968](https://github.com/vllm-project/vllm/pull/65968) |
| `rust/src/chat/src/renderer/glm5_next/encoding.rs` | [#62424](https://github.com/vllm-project/vllm/pull/62424), [#68922](https://github.com/vllm-project/vllm/pull/68922), [#70796](https://github.com/vllm-project/vllm/pull/70796) |
| `rust/src/chat/src/renderer/glm5_next/fixtures/glm_5_3.jinja` | [#62424](https://github.com/vllm-project/vllm/pull/62424) |
| `rust/src/chat/src/renderer/glm5_next/fixtures/glm_5_3_flash.jinja` | [#62424](https://github.com/vllm-project/vllm/pull/62424) |
| `rust/src/chat/src/renderer/glm5_next/fixtures/test_cases.json` | [#62424](https://github.com/vllm-project/vllm/pull/62424) |
| `rust/src/chat/src/renderer/glm5_next/mod.rs` | [#62424](https://github.com/vllm-project/vllm/pull/62424), [#70796](https://github.com/vllm-project/vllm/pull/70796) |
| `rust/src/chat/src/renderer/glm5_next/tests.rs` | [#62424](https://github.com/vllm-project/vllm/pull/62424), [#68922](https://github.com/vllm-project/vllm/pull/68922), [#70796](https://github.com/vllm-project/vllm/pull/70796) |
| `rust/src/chat/tests/grammar_replay/GLM-5.2-FP8.txt` | no retained PR matched this path |
| `tests/evals/gsm8k/configs/GLM-5.2-MXFP4-TP1-PCP4-DCP4-EP-ROCm.yaml` | no retained PR matched this path |
| `tests/evals/gsm8k/configs/GLM-5.2-MXFP4-TP1-PCP4-EP-ROCm.yaml` | [#66321](https://github.com/vllm-project/vllm/pull/66321) |
| `tests/evals/gsm8k/configs/GLM-5.2-MXFP4-TP2-PCP2-EP-ROCm.yaml` | [#66321](https://github.com/vllm-project/vllm/pull/66321) |
| `tests/evals/gsm8k/configs/GLM-5.2-NVFP4-HiSparse.yaml` | no retained PR matched this path |
| `tests/evals/gsm8k/configs/GLM-5.2-NVFP4-TP1-PCP4-DCP4-EP.yaml` | no retained PR matched this path |
| `tests/evals/gsm8k/configs/GLM-5.2-NVFP4-TP1-PCP4-EP.yaml` | [#51015](https://github.com/vllm-project/vllm/pull/51015), [#66616](https://github.com/vllm-project/vllm/pull/66616) |
| `tests/evals/gsm8k/configs/GLM-5.2-NVFP4-TP2-PCP2-EP.yaml` | no retained PR matched this path |
| `tests/models/deepseek_v32/test_glm53_decode_kernels.py` | [#74799](https://github.com/vllm-project/vllm/pull/74799) |
| `tests/models/glm5next/__init__.py` | [#55736](https://github.com/vllm-project/vllm/pull/55736) |
| `tests/models/glm5next/test_epd_metadata.py` | [#64071](https://github.com/vllm-project/vllm/pull/64071), [#67237](https://github.com/vllm-project/vllm/pull/67237) |
| `tests/models/glm5next/test_kda_conv_weight_refit.py` | [#56327](https://github.com/vllm-project/vllm/pull/56327), [#60991](https://github.com/vllm-project/vllm/pull/60991), [#63544](https://github.com/vllm-project/vllm/pull/63544) |
| `tests/models/glm5next/test_kda_flashinfer.py` | [#63544](https://github.com/vllm-project/vllm/pull/63544) |
| `tests/models/glm5next/test_kda_o_norm.py` | [#66219](https://github.com/vllm-project/vllm/pull/66219) |
| `tests/models/glm5next/test_kda_prefill_conv.py` | [#66884](https://github.com/vllm-project/vllm/pull/66884) |
| `tests/models/glm5next/test_kda_recurrent.py` | [#55736](https://github.com/vllm-project/vllm/pull/55736), [#56960](https://github.com/vllm-project/vllm/pull/56960), [#56974](https://github.com/vllm-project/vllm/pull/56974), [#57979](https://github.com/vllm-project/vllm/pull/57979), [#60991](https://github.com/vllm-project/vllm/pull/60991), [#63544](https://github.com/vllm-project/vllm/pull/63544), [#66884](https://github.com/vllm-project/vllm/pull/66884) |
| `tests/models/glm5next/test_kda_state_dtype.py` | [#59147](https://github.com/vllm-project/vllm/pull/59147) |
| `tests/models/glm5next/test_mega_moe.py` | [#60895](https://github.com/vllm-project/vllm/pull/60895), [#66812](https://github.com/vllm-project/vllm/pull/66812), [#67040](https://github.com/vllm-project/vllm/pull/67040) |
| `tests/models/glm5next/test_modelopt_dequant.py` | [#66882](https://github.com/vllm-project/vllm/pull/66882) |
| `tests/models/glm5next/test_online_quantization.py` | [#64373](https://github.com/vllm-project/vllm/pull/64373) |
| `tests/models/glm5next/test_sequence_parallel.py` | [#57387](https://github.com/vllm-project/vllm/pull/57387), [#58061](https://github.com/vllm-project/vllm/pull/58061) |
| `tests/models/glm5next/test_sparse_indexer_topk_dispatch.py` | [#57327](https://github.com/vllm-project/vllm/pull/57327), [#57546](https://github.com/vllm-project/vllm/pull/57546), [#58167](https://github.com/vllm-project/vllm/pull/58167) |
| `tests/models/glm5next/test_specialized_decode_all_reduce_norm.py` | [#63102](https://github.com/vllm-project/vllm/pull/63102), [#70003](https://github.com/vllm-project/vllm/pull/70003) |
| `tests/models/glm5next/test_specialized_decode_ar_mhc.py` | [#63102](https://github.com/vllm-project/vllm/pull/63102), [#69001](https://github.com/vllm-project/vllm/pull/69001), [#69443](https://github.com/vllm-project/vllm/pull/69443), [#70003](https://github.com/vllm-project/vllm/pull/70003), [#72496](https://github.com/vllm-project/vllm/pull/72496), [#73101](https://github.com/vllm-project/vllm/pull/73101) |
| `tests/models/glm5next/test_specialized_decode_dense_mlp.py` | [#63102](https://github.com/vllm-project/vllm/pull/63102), [#69443](https://github.com/vllm-project/vllm/pull/69443), [#70003](https://github.com/vllm-project/vllm/pull/70003) |
| `tests/models/glm5next/test_specialized_decode_dsa_attention.py` | [#63102](https://github.com/vllm-project/vllm/pull/63102), [#69443](https://github.com/vllm-project/vllm/pull/69443), [#70003](https://github.com/vllm-project/vllm/pull/70003) |
| `tests/models/glm5next/test_specialized_decode_indexer.py` | [#63102](https://github.com/vllm-project/vllm/pull/63102), [#70003](https://github.com/vllm-project/vllm/pull/70003) |
| `tests/models/glm5next/test_specialized_decode_kda.py` | [#63102](https://github.com/vllm-project/vllm/pull/63102), [#69443](https://github.com/vllm-project/vllm/pull/69443), [#70003](https://github.com/vllm-project/vllm/pull/70003) |
| `tests/models/glm5next/test_specialized_decode_kpool.py` | [#63102](https://github.com/vllm-project/vllm/pull/63102), [#70003](https://github.com/vllm-project/vllm/pull/70003) |
| `tests/models/glm5next/test_specialized_decode_logits_gather.py` | [#63102](https://github.com/vllm-project/vllm/pull/63102), [#70003](https://github.com/vllm-project/vllm/pull/70003) |
| `tests/models/glm5next/test_specialized_decode_mega_moe.py` | [#63102](https://github.com/vllm-project/vllm/pull/63102), [#69443](https://github.com/vllm-project/vllm/pull/69443) |
| `tests/models/glm5next/test_specialized_decode_shared_expert.py` | [#63102](https://github.com/vllm-project/vllm/pull/63102), [#69443](https://github.com/vllm-project/vllm/pull/69443), [#70003](https://github.com/vllm-project/vllm/pull/70003) |
| `tests/models/glm5next/tp4.py` | [#63102](https://github.com/vllm-project/vllm/pull/63102) |
| `tests/models/multimodal/processing/test_glm5next.py` | [#55389](https://github.com/vllm-project/vllm/pull/55389), [#55647](https://github.com/vllm-project/vllm/pull/55647), [#57387](https://github.com/vllm-project/vllm/pull/57387), [#59565](https://github.com/vllm-project/vllm/pull/59565), [#64071](https://github.com/vllm-project/vllm/pull/64071), [#64644](https://github.com/vllm-project/vllm/pull/64644), [#67237](https://github.com/vllm-project/vllm/pull/67237), [#74551](https://github.com/vllm-project/vllm/pull/74551) |
| `tests/v1/attention/test_glm5next_indexer_block_sizes.py` | [#57169](https://github.com/vllm-project/vllm/pull/57169) |
| `tests/v1/attention/test_rocm_glm5next_sparse.py` | [#53906](https://github.com/vllm-project/vllm/pull/53906), [#55239](https://github.com/vllm-project/vllm/pull/55239), [#57169](https://github.com/vllm-project/vllm/pull/57169), [#58008](https://github.com/vllm-project/vllm/pull/58008) |
| `vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py` | [#49791](https://github.com/vllm-project/vllm/pull/49791), [#62843](https://github.com/vllm-project/vllm/pull/62843), [#64481](https://github.com/vllm-project/vllm/pull/64481), [#64504](https://github.com/vllm-project/vllm/pull/64504), [#65706](https://github.com/vllm-project/vllm/pull/65706) |
| `vllm/models/deepseek_v32/nvidia/glm53_decode/__init__.py` | [#74799](https://github.com/vllm-project/vllm/pull/74799) |
| `vllm/models/deepseek_v32/nvidia/glm53_decode/all_reduce_norm.py` | [#74799](https://github.com/vllm-project/vllm/pull/74799) |
| `vllm/models/deepseek_v32/nvidia/glm53_decode/attention.py` | [#74799](https://github.com/vllm-project/vllm/pull/74799) |
| `vllm/models/deepseek_v32/nvidia/glm53_decode/fp8.py` | [#74799](https://github.com/vllm-project/vllm/pull/74799) |
| `vllm/models/deepseek_v32/nvidia/glm53_decode/gemv.py` | [#74799](https://github.com/vllm-project/vllm/pull/74799) |
| `vllm/models/deepseek_v32/nvidia/glm53_decode/moe.py` | [#74799](https://github.com/vllm-project/vllm/pull/74799) |
| `vllm/models/glm5next/__init__.py` | [#53906](https://github.com/vllm-project/vllm/pull/53906), [#56176](https://github.com/vllm-project/vllm/pull/56176) |
| `vllm/models/glm5next/amd/__init__.py` | [#53906](https://github.com/vllm-project/vllm/pull/53906) |
| `vllm/models/glm5next/amd/ops/__init__.py` | [#53906](https://github.com/vllm-project/vllm/pull/53906) |
| `vllm/models/glm5next/amd/ops/kpool_compress.py` | [#53906](https://github.com/vllm-project/vllm/pull/53906), [#55214](https://github.com/vllm-project/vllm/pull/55214), [#58454](https://github.com/vllm-project/vllm/pull/58454), [#60919](https://github.com/vllm-project/vllm/pull/60919), [#61243](https://github.com/vllm-project/vllm/pull/61243), [#63910](https://github.com/vllm-project/vllm/pull/63910), [#76117](https://github.com/vllm-project/vllm/pull/76117) |
| `vllm/models/glm5next/amd/ops/third_party/__init__.py` | [#53906](https://github.com/vllm-project/vllm/pull/53906) |
| `vllm/models/glm5next/amd/ops/third_party/kda/__init__.py` | [#53906](https://github.com/vllm-project/vllm/pull/53906) |
| `vllm/models/glm5next/amd/ops/third_party/kda/fused_recurrent.py` | [#53906](https://github.com/vllm-project/vllm/pull/53906), [#57979](https://github.com/vllm-project/vllm/pull/57979) |
| `vllm/models/glm5next/amd/ops/third_party/kda/kernels.py` | [#53906](https://github.com/vllm-project/vllm/pull/53906), [#57979](https://github.com/vllm-project/vllm/pull/57979) |
| `vllm/models/glm5next/amd/sparse_indexer.py` | [#55358](https://github.com/vllm-project/vllm/pull/55358), [#57425](https://github.com/vllm-project/vllm/pull/57425), [#57701](https://github.com/vllm-project/vllm/pull/57701), [#58167](https://github.com/vllm-project/vllm/pull/58167), [#59211](https://github.com/vllm-project/vllm/pull/59211), [#60753](https://github.com/vllm-project/vllm/pull/60753), [#60919](https://github.com/vllm-project/vllm/pull/60919), [#63910](https://github.com/vllm-project/vllm/pull/63910) |
| `vllm/models/glm5next/common/__init__.py` | [#56176](https://github.com/vllm-project/vllm/pull/56176) |
| `vllm/models/glm5next/common/attention.py` | [#55222](https://github.com/vllm-project/vllm/pull/55222), [#55358](https://github.com/vllm-project/vllm/pull/55358), [#56176](https://github.com/vllm-project/vllm/pull/56176), [#56327](https://github.com/vllm-project/vllm/pull/56327), [#57169](https://github.com/vllm-project/vllm/pull/57169), [#57387](https://github.com/vllm-project/vllm/pull/57387), [#57701](https://github.com/vllm-project/vllm/pull/57701), [#58454](https://github.com/vllm-project/vllm/pull/58454), [#59211](https://github.com/vllm-project/vllm/pull/59211), [#76117](https://github.com/vllm-project/vllm/pull/76117) |
| `vllm/models/glm5next/common/kda.py` | [#56176](https://github.com/vllm-project/vllm/pull/56176), [#56960](https://github.com/vllm-project/vllm/pull/56960), [#57387](https://github.com/vllm-project/vllm/pull/57387), [#59147](https://github.com/vllm-project/vllm/pull/59147), [#60919](https://github.com/vllm-project/vllm/pull/60919), [#60991](https://github.com/vllm-project/vllm/pull/60991), [#61614](https://github.com/vllm-project/vllm/pull/61614), [#63544](https://github.com/vllm-project/vllm/pull/63544), [#64373](https://github.com/vllm-project/vllm/pull/64373), [#66219](https://github.com/vllm-project/vllm/pull/66219), [#66884](https://github.com/vllm-project/vllm/pull/66884) |
| `vllm/models/glm5next/common/model.py` | [#55389](https://github.com/vllm-project/vllm/pull/55389), [#56176](https://github.com/vllm-project/vllm/pull/56176), [#56327](https://github.com/vllm-project/vllm/pull/56327), [#56983](https://github.com/vllm-project/vllm/pull/56983), [#57387](https://github.com/vllm-project/vllm/pull/57387), [#58061](https://github.com/vllm-project/vllm/pull/58061), [#59147](https://github.com/vllm-project/vllm/pull/59147), [#59221](https://github.com/vllm-project/vllm/pull/59221), [#60763](https://github.com/vllm-project/vllm/pull/60763), [#60895](https://github.com/vllm-project/vllm/pull/60895), [#60991](https://github.com/vllm-project/vllm/pull/60991), [#63102](https://github.com/vllm-project/vllm/pull/63102), ... (19 total) |
| `vllm/models/glm5next/common/modelopt_dequant.py` | [#66882](https://github.com/vllm-project/vllm/pull/66882) |
| `vllm/models/glm5next/common/mtp.py` | [#56176](https://github.com/vllm-project/vllm/pull/56176), [#57387](https://github.com/vllm-project/vllm/pull/57387), [#59221](https://github.com/vllm-project/vllm/pull/59221), [#60895](https://github.com/vllm-project/vllm/pull/60895), [#63102](https://github.com/vllm-project/vllm/pull/63102), [#66882](https://github.com/vllm-project/vllm/pull/66882), [#69001](https://github.com/vllm-project/vllm/pull/69001), [#70003](https://github.com/vllm-project/vllm/pull/70003) |
| `vllm/models/glm5next/common/multimodal.py` | [#55389](https://github.com/vllm-project/vllm/pull/55389), [#55647](https://github.com/vllm-project/vllm/pull/55647), [#56176](https://github.com/vllm-project/vllm/pull/56176), [#57387](https://github.com/vllm-project/vllm/pull/57387), [#59126](https://github.com/vllm-project/vllm/pull/59126), [#59565](https://github.com/vllm-project/vllm/pull/59565), [#64071](https://github.com/vllm-project/vllm/pull/64071), [#65778](https://github.com/vllm-project/vllm/pull/65778), [#66882](https://github.com/vllm-project/vllm/pull/66882), [#67194](https://github.com/vllm-project/vllm/pull/67194), [#67235](https://github.com/vllm-project/vllm/pull/67235), [#67237](https://github.com/vllm-project/vllm/pull/67237), ... (13 total) |
| `vllm/models/glm5next/common/sparse_indexer.py` | [#55358](https://github.com/vllm-project/vllm/pull/55358), [#60229](https://github.com/vllm-project/vllm/pull/60229) |
| `vllm/models/glm5next/nvidia/__init__.py` | [#55214](https://github.com/vllm-project/vllm/pull/55214) |
| `vllm/models/glm5next/nvidia/mega_moe.py` | [#60895](https://github.com/vllm-project/vllm/pull/60895), [#66812](https://github.com/vllm-project/vllm/pull/66812), [#67040](https://github.com/vllm-project/vllm/pull/67040) |
| `vllm/models/glm5next/nvidia/model_state.py` | [#63102](https://github.com/vllm-project/vllm/pull/63102) |
| `vllm/models/glm5next/nvidia/ops/__init__.py` | [#55214](https://github.com/vllm-project/vllm/pull/55214) |
| `vllm/models/glm5next/nvidia/ops/kda_prefill_conv.py` | [#66884](https://github.com/vllm-project/vllm/pull/66884) |
| `vllm/models/glm5next/nvidia/ops/kpool_compress.py` | [#53906](https://github.com/vllm-project/vllm/pull/53906), [#55214](https://github.com/vllm-project/vllm/pull/55214), [#57169](https://github.com/vllm-project/vllm/pull/57169), [#57477](https://github.com/vllm-project/vllm/pull/57477), [#58454](https://github.com/vllm-project/vllm/pull/58454), [#61243](https://github.com/vllm-project/vllm/pull/61243), [#63102](https://github.com/vllm-project/vllm/pull/63102), [#76881](https://github.com/vllm-project/vllm/pull/76881) |
| ... | 35 more files omitted from table; all were used for git tracing. |

## PR Coverage Summary

- Git timeline checked through [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a) on 2026-12-26
- Git-traced PRs: 89
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 89
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-08-03 | [#49791](https://github.com/vllm-project/vllm/pull/49791) | merged | [Kernel] Extend CuTe DSL skinny GEMM to GLM-5.2 | `vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py` |
| 2026-08-04 | [#51015](https://github.com/vllm-project/vllm/pull/51015) | merged | [CI] Stabilize GLM-5.2 PCP evaluation | `tests/evals/gsm8k/configs/GLM-5.2-NVFP4-TP1-PCP4-EP.yaml` |
| 2026-08-27 | [#53785](https://github.com/vllm-project/vllm/pull/53785) | merged | [Attention] Enable dense and masked MHA for GLM-5 | `benchmarks/attention_benchmarks/configs/mla_sparse_masked_mha_vs_mqa_glm5.yaml` |
| 2026-09-03 | [#53906](https://github.com/vllm-project/vllm/pull/53906) | merged | [Model] add GLM-5.3-Flash support | `vllm/models/glm5next/amd/ops/third_party/kda/kernels.py`, `vllm/models/glm5next/nvidia/ops/third_party/kda/kernels.py`, `vllm/models/glm5next/nvidia/ops/kpool_compress.py` |
| 2026-09-04 | [#55214](https://github.com/vllm-project/vllm/pull/55214) | merged | [Bugfix][Docs] Package glm5next nvidia subtree and fix its docstrings | `vllm/models/glm5next/amd/ops/kpool_compress.py`, `vllm/models/glm5next/nvidia/ops/kpool_compress.py`, `vllm/models/glm5next/nvidia/__init__.py` |
| 2026-09-10 | [#55736](https://github.com/vllm-project/vllm/pull/55736) | merged | [Perf][GLM-5.3-Flash] Decode hot-path cleanups: strided KDA recurrent inputs, NoPE MQA query without concat, no duplicate router GEMM | `tests/models/glm5next/test_kda_recurrent.py`, `vllm/models/glm5next/nvidia/ops/third_party/kda/fused_recurrent.py`, `vllm/models/glm5next/nvidia/ops/third_party/kda/kernels.py` |
| 2026-09-11 | [#55239](https://github.com/vllm-project/vllm/pull/55239) | merged | [ROCm][Bugfix] Route GLM-5.3-Flash MTP through ragged sparse MLA | `tests/v1/attention/test_rocm_glm5next_sparse.py`, `vllm/v1/attention/backends/mla/rocm_aiter_mla_sparse.py` |
| 2026-09-16 | [#55358](https://github.com/vllm-project/vllm/pull/55358) | merged | [Refactor][GLM-5.3-Flash] Move sparse_attn_indexer_kpool into the model folder and split AMD/NVIDIA | `vllm/models/glm5next/amd/sparse_indexer.py`, `vllm/models/glm5next/nvidia/sparse_indexer.py`, `vllm/models/glm5next/common/sparse_indexer.py` |
| 2026-09-16 | [#56176](https://github.com/vllm-project/vllm/pull/56176) | merged | [ROCm] [Bugfix] Enable Load and Inference of GLM-5.3-Flash Quark MXFP4 Checkpoint | `vllm/models/glm5next/common/model.py`, `vllm/models/glm5next/__init__.py`, `vllm/models/glm5next/common/__init__.py` |
| 2026-09-18 | [#57327](https://github.com/vllm-project/vllm/pull/57327) | merged | [Perf][GLM5.3-Flash] Use cooperative top-k for small GLM decode batches | `tests/models/glm5next/test_sparse_indexer_topk_dispatch.py`, `vllm/models/glm5next/nvidia/sparse_indexer.py` |
| 2026-09-18 | [#57425](https://github.com/vllm-project/vllm/pull/57425) | merged | [Bugfix][ROCm] Alias SparseAttnIndexerKpool.forward_cuda to forward_native (GLM-5.3-Flash boot crash) | `vllm/models/glm5next/amd/sparse_indexer.py` |
| 2026-09-19 | [#57701](https://github.com/vllm-project/vllm/pull/57701) | merged | [GLM5.3 Perf] Size the GLM-5 sparse indexer decode workspace, 3072 MiB GPU memory saved | `vllm/models/glm5next/amd/sparse_indexer.py`, `vllm/models/glm5next/nvidia/sparse_indexer.py`, `vllm/models/glm5next/common/attention.py` |
| 2026-09-20 | [#57477](https://github.com/vllm-project/vllm/pull/57477) | merged | [Bugfix][GLM-5.3-Flash] Address kpool tail blocks by the padded indexer stride in the NVIDIA prefill seed kernel | `vllm/models/glm5next/nvidia/ops/kpool_compress.py` |
| 2026-09-20 | [#57546](https://github.com/vllm-project/vllm/pull/57546) | merged | [GLM-5.3-Flash] Route kpool indexer top-k through the shared SparseIndexerTopk dispatcher | `vllm/models/glm5next/nvidia/sparse_indexer.py`, `tests/models/glm5next/test_sparse_indexer_topk_dispatch.py` |
| 2026-09-22 | [#58061](https://github.com/vllm-project/vllm/pull/58061) | merged | [Bugfix][GLM-5.3-Flash] Run the dense MLP layers on the sequence-parallel shard | `tests/models/glm5next/test_sequence_parallel.py`, `vllm/models/glm5next/common/model.py` |
| 2026-09-25 | [#55270](https://github.com/vllm-project/vllm/pull/55270) | merged | [Bugfix] GLM-5.3-Flash: launch the kpool paged MQA logits in the varlen mode its schedule was built with | `vllm/models/glm5next/nvidia/sparse_indexer.py` |
| 2026-09-25 | [#58454](https://github.com/vllm-project/vllm/pull/58454) | merged | [Bugfix][GLM-5.3-Flash] kpool corruption with speculative decoding | `vllm/models/glm5next/amd/ops/kpool_compress.py`, `vllm/models/glm5next/nvidia/ops/kpool_compress.py`, `vllm/models/glm5next/common/attention.py` |
| 2026-09-29 | [#55222](https://github.com/vllm-project/vllm/pull/55222) | merged | [Bugfix] GLM-5.3-Flash: fp8 plan dtype on SM90 sparse MLA, and right-size the indexer prefill workspace | `vllm/models/glm5next/common/attention.py` |
| 2026-09-29 | [#55647](https://github.com/vllm-project/vllm/pull/55647) | merged | [Bugfix][GLM-5.3-Flash] Take video placeholder timestamps from the pixel path's frame sampler | `tests/models/multimodal/processing/test_glm5next.py`, `vllm/models/glm5next/common/multimodal.py` |
| 2026-09-29 | [#56960](https://github.com/vllm-project/vllm/pull/56960) | merged | [Feat][Model] Enable KDA prefill checkpoints for GLM-5.3-Flash | `tests/models/glm5next/test_kda_recurrent.py`, `vllm/models/glm5next/common/kda.py` |
| 2026-09-30 | [#55389](https://github.com/vllm-project/vllm/pull/55389) | merged | [Model] Extend device-side mm normalization to GLM4V/GLM5Next | `tests/models/multimodal/processing/test_glm5next.py`, `vllm/models/glm5next/common/multimodal.py`, `vllm/models/glm5next/common/model.py` |
| 2026-09-30 | [#57979](https://github.com/vllm-project/vllm/pull/57979) | merged | [ROCm][Perf][GLM-5.3-Flash] Stride-aware decode KDA | `vllm/models/glm5next/amd/ops/third_party/kda/fused_recurrent.py`, `vllm/models/glm5next/amd/ops/third_party/kda/kernels.py`, `tests/models/glm5next/test_kda_recurrent.py` |
| 2026-09-30 | [#58008](https://github.com/vllm-project/vllm/pull/58008) | merged | [ROCm][Perf][GLM-5.3-Flash] "Fit kpool top-k indices to AITER" with a single Triton kernel | `tests/v1/attention/test_rocm_glm5next_sparse.py`, `vllm/v1/attention/backends/mla/rocm_aiter_mla_sparse.py` |
| 2026-10-02 | [#57387](https://github.com/vllm-project/vllm/pull/57387) | merged | [Model] Use upstream GLM-5.3 and Qwen4-Exp configs and processor | `tests/transformers_utils/processors/test_glm5next.py`, `vllm/models/glm5next/common/multimodal.py`, `vllm/models/glm5next/common/model.py` |
| 2026-10-02 | [#58167](https://github.com/vllm-project/vllm/pull/58167) | merged | [ROCm][Perf][GLM-5.3-Flash] Add AITER topk backend for decodes | `tests/models/glm5next/test_sparse_indexer_topk_dispatch.py`, `vllm/models/glm5next/amd/sparse_indexer.py` |
| 2026-10-02 | [#59126](https://github.com/vllm-project/vllm/pull/59126) | merged | [Bugfix][Multimodal] Fix GLM-5.3-Flash vision tower crashes on image input | `vllm/models/glm5next/common/multimodal.py` |
| 2026-10-02 | [#59565](https://github.com/vllm-project/vllm/pull/59565) | merged | [Bugfix][GLM-5.3] Size the image encoder cache from the exact token ceiling | `tests/models/multimodal/processing/test_glm5next.py`, `vllm/models/glm5next/common/multimodal.py` |
| 2026-10-05 | [#56974](https://github.com/vllm-project/vllm/pull/56974) | merged | [Bugfix][GLM-5.3-Flash] Keep batch x heads out of gridDim.z in the GLM-5.3-Flash fused recurrent KDA kernel | `tests/models/glm5next/test_kda_recurrent.py`, `vllm/models/glm5next/nvidia/ops/third_party/kda/fused_recurrent.py`, `vllm/models/glm5next/nvidia/ops/third_party/kda/kernels.py` |
| 2026-10-05 | [#59211](https://github.com/vllm-project/vllm/pull/59211) | merged | [Model][GLM-5.3-Flash] Support DCP for the kpool sparse indexer | `vllm/models/glm5next/nvidia/sparse_indexer.py`, `vllm/models/glm5next/amd/sparse_indexer.py`, `vllm/models/glm5next/common/attention.py` |
| 2026-10-07 | [#59221](https://github.com/vllm-project/vllm/pull/59221) | merged | [ROCm][Perf][GLM-5.3-Flash] Enable AITER fused shared experts on gfx950 | `vllm/models/glm5next/common/model.py`, `vllm/models/glm5next/common/mtp.py` |
| 2026-10-08 | [#60032](https://github.com/vllm-project/vllm/pull/60032) | merged | [Model][GLM-5.3-Flash] Warm up the DCP top-k merge kernels for the kpool indexer | `vllm/models/glm5next/nvidia/sparse_indexer.py` |
| 2026-10-08 | [#56983](https://github.com/vllm-project/vllm/pull/56983) | merged | [Spec Decode][Model] Support DFlash2 draft models with GLM-5.3-Flash | `vllm/models/glm5next/common/model.py` |
| 2026-10-09 | [#60763](https://github.com/vllm-project/vllm/pull/60763) | merged | [Bugfix][Spec Decode] Fix GLM-5.3-Flash DFlash2/EAGLE3 aux hidden-state capture with the upstream config | `vllm/models/glm5next/common/model.py` |
| 2026-10-09 | [#57169](https://github.com/vllm-project/vllm/pull/57169) | merged | [KV Cache] GLM-5.3-Flash: use the generic packed KV layout; CircularBufferSpec tail with speculative ring slots | `vllm/models/glm5next/common/attention.py`, `vllm/model_executor/layers/attention/mla_attention.py`, `vllm/models/glm5next/nvidia/ops/kpool_compress.py` |
| 2026-10-11 | [#54951](https://github.com/vllm-project/vllm/pull/54951) | merged | [Perf][GLM-5.3-Flash] Shard long-context indexer prefill rows across TP | `vllm/models/glm5next/nvidia/sparse_indexer.py` |
| 2026-10-11 | [#59147](https://github.com/vllm-project/vllm/pull/59147) | merged | [Bugfix][GLM-5.3-Flash] Honor `--mamba-ssm-cache-dtype` for the KDA recurrent state | `tests/models/glm5next/test_kda_state_dtype.py`, `vllm/models/glm5next/common/kda.py`, `vllm/models/glm5next/common/model.py` |
| 2026-10-14 | [#60753](https://github.com/vllm-project/vllm/pull/60753) | merged | [Perf][ROCm][GLM-5.3-Flash] AITER prefill indexer topk | `vllm/models/glm5next/amd/sparse_indexer.py` |
| 2026-10-22 | [#62843](https://github.com/vllm-project/vllm/pull/62843) | merged | [Perf][GLM-5.3] Enable GLM low-latency BF16 GEMM on SM107 | `vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py` |
| 2026-10-27 | [#60991](https://github.com/vllm-project/vllm/pull/60991) | merged | [Bugfix] Fuse GLM-5.3 KDA q\|k\|v convs into one conv1d parameter | `tests/models/glm5next/test_kda_conv_weight_refit.py`, `vllm/models/glm5next/common/kda.py`, `tests/models/glm5next/test_kda_recurrent.py` |
| 2026-10-29 | [#64481](https://github.com/vllm-project/vllm/pull/64481) | merged | [Perf][GLM-5.3] Enable GLM low-latency BF16 GEMM on SM100 | `vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py` |
| 2026-10-29 | [#60229](https://github.com/vllm-project/vllm/pull/60229) | merged | [Spec Decode][GLM-5.3-Flash] Support adaptive verification | `vllm/models/glm5next/common/sparse_indexer.py` |
| 2026-10-30 | [#64071](https://github.com/vllm-project/vllm/pull/64071) | merged | [EPD] Metadata-only image and video inputs for GLM-5.3-Flash | `tests/models/multimodal/processing/test_glm5next.py`, `tests/models/glm5next/test_epd_metadata.py`, `vllm/models/glm5next/common/multimodal.py` |
| 2026-10-30 | [#64644](https://github.com/vllm-project/vllm/pull/64644) | merged | [CI] Fix mypy errors in test_glm5next.py | `tests/models/multimodal/processing/test_glm5next.py` |
| 2026-10-30 | [#62424](https://github.com/vllm-project/vllm/pull/62424) | merged | [Rust Frontend] Add native GLM-5.3 / GLM-5.3-Flash chat rendering | `recipes/models/zai-org/GLM-5.3.yaml`, `recipes/models/zai-org/GLM-5.3-Flash.yaml`, `rust/src/chat/src/renderer/glm5_next/fixtures/test_cases.json` |
| 2026-10-31 | [#61614](https://github.com/vllm-project/vllm/pull/61614) | merged | [Perf][GLM-5.3-Flash] Update FlashKDA pin, consume row-strided QKV directly | `vllm/models/glm5next/common/kda.py` |
| 2026-11-04 | [#60919](https://github.com/vllm-project/vllm/pull/60919) | merged | [JIT][ROCm] Fully warmup GLM-5.3-Flash | `vllm/models/glm5next/amd/ops/kpool_compress.py`, `vllm/models/glm5next/amd/sparse_indexer.py`, `vllm/models/glm5next/common/kda.py` |
| 2026-11-05 | [#60895](https://github.com/vllm-project/vllm/pull/60895) | merged | [Perf][GLM-5.3-Flash] DeepGEMM FP8 MegaMoE with fused shared experts | `tests/models/glm5next/test_mega_moe.py`, `vllm/models/glm5next/nvidia/mega_moe.py`, `vllm/models/glm5next/common/model.py` |
| 2026-11-06 | [#65968](https://github.com/vllm-project/vllm/pull/65968) | merged | [Docs][ROCm] Fix stale AMD recipe images for GLM-5 and GLM-5.1 | `recipes/models/zai-org/GLM-5.1.yaml`, `recipes/models/zai-org/GLM-5.yaml` |
| 2026-11-06 | [#65778](https://github.com/vllm-project/vllm/pull/65778) | merged | [Bugfix][Multimodal] Fix FlashInfer ViT attention for GLM-4.1V, GLM-OCR and GLM-5.3-Flash | `vllm/models/glm5next/common/multimodal.py` |
| 2026-11-09 | [#66616](https://github.com/vllm-project/vllm/pull/66616) | merged | [CI] Fit the GLM-5.2 TP1-PCP4 eval's KV cache on B200 | `tests/evals/gsm8k/configs/GLM-5.2-NVFP4-TP1-PCP4-EP.yaml` |
| 2026-11-09 | [#66321](https://github.com/vllm-project/vllm/pull/66321) | merged | [ROCm][CI] Support prefill context parallel for GLM-5.2 sparse MLA and mirror LM Eval PCP | `tests/evals/gsm8k/configs/GLM-5.2-MXFP4-TP2-PCP2-EP-ROCm.yaml`, `tests/evals/gsm8k/configs/GLM-5.2-MXFP4-TP1-PCP4-EP-ROCm.yaml`, `vllm/models/deepseek_v32/amd/rocm.py` |
| 2026-11-10 | [#63102](https://github.com/vllm-project/vllm/pull/63102) | merged | [Perf][GLM-5.3-Flash] Specialized decode for GB300 TP4 | `vllm/models/glm5next/nvidia/specialized_decode/grouped_moe.py`, `vllm/models/glm5next/nvidia/specialized_decode/all_reduce_mhc.py`, `vllm/models/glm5next/nvidia/specialized_decode/cutedsl/primitives.py` |
| 2026-11-12 | [#67040](https://github.com/vllm-project/vllm/pull/67040) | merged | [Perf][GLM-5.3] DeepGEMM BF16 MegaMoE for unquantized checkpoints | `tests/models/glm5next/test_mega_moe.py`, `vllm/models/glm5next/nvidia/mega_moe.py`, `vllm/models/glm5next/common/model.py` |
| 2026-11-12 | [#65521](https://github.com/vllm-project/vllm/pull/65521) | merged | [Perf][mHC] use FlashInfer mega mHC for MHCFusedPostPreOp (GLM-5.3-Fl… | `vllm/models/glm5next/common/model.py` |
| 2026-11-12 | [#67099](https://github.com/vllm-project/vllm/pull/67099) | merged | [GLM-5.3-Flash Perf] Enable `latency_specialized` by default, 27.0% E2E Throughput improvement | `vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py` |
| 2026-11-12 | [#67104](https://github.com/vllm-project/vllm/pull/67104) | merged | [GLM-5.3-Flash Perf] Skip unused MTP post-attention rows, 4.2% E2E throughput improvement | `vllm/models/glm5next/nvidia/specialized_decode/runtime/decode.py`, `vllm/models/glm5next/nvidia/specialized_decode/runtime/draft.py` |
| 2026-11-12 | [#61243](https://github.com/vllm-project/vllm/pull/61243) | merged | [HiSparse] GLM-5.3-Flash support | `vllm/models/glm5next/amd/ops/kpool_compress.py`, `vllm/models/glm5next/nvidia/ops/kpool_compress.py` |
| 2026-11-13 | [#67235](https://github.com/vllm-project/vllm/pull/67235) | merged | [Kernel][GLM-5.3-Flash] Fused in-place q/k RMSNorm + RoPE and residual add inside RMSNorm | `vllm/models/glm5next/common/multimodal.py` |
| 2026-11-13 | [#66219](https://github.com/vllm-project/vllm/pull/66219) | merged | [ROCm][Perf][GLM-5.3-Flash] Keep the fused gated RMSNorm for the KDA o_norm | `tests/models/glm5next/test_kda_o_norm.py`, `vllm/models/glm5next/common/kda.py`, `vllm/third_party/flash_linear_attention/ops/kda.py` |
| 2026-11-13 | [#67194](https://github.com/vllm-project/vllm/pull/67194) | merged | [Perf][GLM-5.3] build eager attention metadata on the host for ViT | `vllm/models/glm5next/common/multimodal.py` |
| 2026-11-16 | [#67237](https://github.com/vllm-project/vllm/pull/67237) | merged | [Multimodal] Require Rust preprocessing for GLM-5.3-Flash | `tests/models/multimodal/processing/test_glm5next.py`, `vllm/models/glm5next/common/multimodal.py`, `tests/models/glm5next/test_epd_metadata.py` |
| 2026-11-17 | [#65706](https://github.com/vllm-project/vllm/pull/65706) | merged | [Perf][GLM-5.3] Add FlashInfer warp split-K GEMMs to the SM107 low-latency table and fix q_b's M=1 fallback | `vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py` |
| 2026-11-18 | [#64373](https://github.com/vllm-project/vllm/pull/64373) | merged | [Quantization][GLM-5.3] Let online quantization reach the BF16 attention projections | `tests/models/glm5next/test_online_quantization.py`, `vllm/models/glm5next/common/model.py`, `vllm/models/glm5next/common/kda.py` |
| 2026-11-18 | [#63544](https://github.com/vllm-project/vllm/pull/63544) | merged | [Perf][GLM-5.3-Flash] KDA decode and prefill through FlashInfer | `vllm/models/glm5next/common/kda.py`, `tests/models/glm5next/test_kda_flashinfer.py`, `tests/models/glm5next/test_kda_recurrent.py` |
| 2026-11-18 | [#63910](https://github.com/vllm-project/vllm/pull/63910) | merged | [ROCm][Perf][GLM-5.3-Flash] Drop int32/int64 copies in the kpool sparse indexer | `vllm/models/glm5next/amd/sparse_indexer.py`, `vllm/models/glm5next/amd/ops/kpool_compress.py` |
| 2026-11-19 | [#56327](https://github.com/vllm-project/vllm/pull/56327) | merged | [LoRA][Model] Add LoRA support for GLM-5.3-Flash | `vllm/models/glm5next/common/model.py`, `tests/models/glm5next/test_kda_conv_weight_refit.py`, `vllm/models/glm5next/common/attention.py` |
| 2026-11-19 | [#66812](https://github.com/vllm-project/vllm/pull/66812) | merged | [Kernel][Perf] Run GLM-5.3-Flash FP8 routed experts in SM90 DeepGEMM Mega MoE | `tests/models/glm5next/test_mega_moe.py`, `vllm/models/glm5next/nvidia/mega_moe.py`, `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py` |
| 2026-11-23 | [#69001](https://github.com/vllm-project/vllm/pull/69001) | merged | [Perf][GLM-5.3-Flash] Enable fused all-reduce + mHC + RMSNorm on Hopper, 8.7%E2E Throughput Improvement | `tests/models/glm5next/test_specialized_decode_ar_mhc.py`, `vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py`, `vllm/models/glm5next/nvidia/specialized_decode/all_reduce_mhc.py` |
| 2026-11-24 | [#68922](https://github.com/vllm-project/vllm/pull/68922) | merged | [Bugfix][Rust Frontend] glm5_next: render developer messages like the HF renderer | `rust/src/chat/src/renderer/glm5_next/tests.rs`, `rust/src/chat/src/renderer/glm5_next/encoding.rs` |
| 2026-11-25 | [#66884](https://github.com/vllm-project/vllm/pull/66884) | merged | [Perf][GLM-5.3-Flash] KDA: planar short conv for chunked prefill on SM10x | `vllm/models/glm5next/nvidia/ops/kda_prefill_conv.py`, `tests/models/glm5next/test_kda_prefill_conv.py`, `vllm/models/glm5next/common/kda.py` |
| 2026-12-01 | [#70796](https://github.com/vllm-project/vllm/pull/70796) | merged | [Rust Frontend] Share one special-token prompt writer between GLM-5 and DeepSeek | `rust/src/chat/src/renderer/glm5_next/encoding.rs`, `rust/src/chat/src/renderer/glm5_next/mod.rs`, `rust/src/chat/src/renderer/glm5_next/tests.rs` |
| 2026-12-02 | [#70003](https://github.com/vllm-project/vllm/pull/70003) | merged | [Perf][GLM-5.3-Flash] Enable full specialized decode on Hopper, 11.8%~12.0% E2E Throughput Improvement | `tests/models/glm5next/test_specialized_decode_ar_mhc.py`, `vllm/models/glm5next/nvidia/specialized_decode/policy.py`, `vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py` |
| 2026-12-08 | [#72496](https://github.com/vllm-project/vllm/pull/72496) | merged | [GLM 5.3 Flash Perf] Support hopper tp8 latency specialized kernel, 30% E2E Throughput Improvement | `vllm/models/glm5next/nvidia/specialized_decode/all_reduce_mhc.py`, `tests/models/glm5next/test_specialized_decode_ar_mhc.py`, `vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py` |
| 2026-12-12 | [#73101](https://github.com/vllm-project/vllm/pull/73101) | merged | [Perf][GLM-5.3-Flash] Use grouped CuTeDSL MoE for Hopper specialized decode, 4.2% E2E Throughput Improvement | `vllm/models/glm5next/nvidia/specialized_decode/cutedsl/hopper_grouped_moe.py`, `vllm/models/glm5next/nvidia/specialized_decode/moe.py`, `vllm/models/glm5next/nvidia/specialized_decode/triton_moe.py` |
| 2026-12-15 | [#74011](https://github.com/vllm-project/vllm/pull/74011) | merged | [Recipe] Add Hygon BW1100 DCU support for GLM-5.3 | `recipes/models/zai-org/GLM-5.3.yaml` |
| 2026-12-15 | [#66882](https://github.com/vllm-project/vllm/pull/66882) | merged | [Model][GLM-5.3] Load ModelOpt mixed-precision checkpoints into BF16 attention and vision | `vllm/models/glm5next/common/modelopt_dequant.py`, `tests/models/glm5next/test_modelopt_dequant.py`, `vllm/models/glm5next/common/mtp.py` |
| 2026-12-16 | [#74551](https://github.com/vllm-project/vllm/pull/74551) | merged | [Bugfix][Multimodal] Fix GLM-5.3 incorrect video token budgets for encoder cache profiling | `tests/models/multimodal/processing/test_glm5next.py`, `vllm/models/glm5next/common/multimodal.py` |
| 2026-12-16 | [#68855](https://github.com/vllm-project/vllm/pull/68855) | merged | [fix] fix GLM5Next KV-scale name remapping for checkpoint compatibility | `vllm/models/glm5next/common/model.py` |
| 2026-12-18 | [#74799](https://github.com/vllm-project/vllm/pull/74799) | merged | [Perf][GLM-5.3] Enable specialized decode on Hopper, 15.3% E2E Throughput Improvement | `vllm/models/deepseek_v32/nvidia/glm53_decode/fp8.py`, `vllm/models/deepseek_v32/nvidia/glm53_decode/__init__.py`, `vllm/models/deepseek_v32/nvidia/glm53_decode/attention.py` |
| 2026-12-19 | [#69443](https://github.com/vllm-project/vllm/pull/69443) | merged | [GLM 5.3 Flash Perf] TP 8 support for specialized decode kernel on Blackwell, 32.2% E2E Throughput Improvement | `vllm/models/glm5next/nvidia/specialized_decode/shared_expert.py`, `vllm/models/glm5next/nvidia/specialized_decode/mega_moe.py`, `tests/models/glm5next/test_specialized_decode_ar_mhc.py` |
| 2026-12-21 | [#64504](https://github.com/vllm-project/vllm/pull/64504) | merged | [Perf][GLM-5.3] Extend GLM low-latency BF16 GEMM table on SM103 | `vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py` |
| 2026-12-21 | [#75046](https://github.com/vllm-project/vllm/pull/75046) | merged | [Recipe][ROCm] ShardQ on GLM-5.3 | `recipes/models/zai-org/GLM-5.3.yaml` |
| 2026-12-22 | [#76688](https://github.com/vllm-project/vllm/pull/76688) | merged | [Recipe] GLM-5.3: add Hygon Channel INT4 W4A8 on BW1100 (DTK 26.10) | `recipes/models/zai-org/GLM-5.3.yaml` |
| 2026-12-23 | [#77221](https://github.com/vllm-project/vllm/pull/77221) | merged | [Recipes] Add GLM-5.4 (MXFP8) for Blackwell and AMD Instinct MI350X / MI355X | `recipes/models/zai-org/GLM-5.4.yaml` |
| 2026-12-24 | [#77384](https://github.com/vllm-project/vllm/pull/77384) | merged | [Recipe] GLM-5.4: add MXFP4-FP8 and INT8 on Zhenwu M890 and 810E | `recipes/models/zai-org/GLM-5.4.yaml` |
| 2026-12-24 | [#77418](https://github.com/vllm-project/vllm/pull/77418) | merged | [Recipe] GLM-5.4: add GB200 (two trays, TP8) | `recipes/models/zai-org/GLM-5.4.yaml` |
| 2026-12-24 | [#77499](https://github.com/vllm-project/vllm/pull/77499) | merged | [Recipe] GLM-5.4: add H200, FP8 default on Hopper, NVFP4 on Blackwell | `recipes/models/zai-org/GLM-5.4.yaml` |
| 2026-12-25 | [#76881](https://github.com/vllm-project/vllm/pull/76881) | merged | [Perf][GLM-5.3-Flash] Avoid materializing K-pool prefill windows on NVIDIA | `vllm/models/glm5next/nvidia/sparse_indexer.py`, `vllm/models/glm5next/nvidia/ops/kpool_compress.py` |
| 2026-12-25 | [#76117](https://github.com/vllm-project/vllm/pull/76117) | merged | [Bugfix][ROCm][GLM-5.3-Flash] Keep the FNUZ NaN byte out of the indexer query on gfx942 | `vllm/models/glm5next/amd/ops/kpool_compress.py`, `vllm/models/glm5next/common/attention.py` |

## Per-PR Diff Audit Cards

### PR #49791 - [Kernel] Extend CuTe DSL skinny GEMM to GLM-5.2

- Link: https://github.com/vllm-project/vllm/pull/49791
- Status/date: merged / 2026-08-03
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py`; associated commits `c8109375733e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +619/-51, 965 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py` added +199/-0 (199 lines); hunks: -0,0 +1,199; symbols: GLM52ProjectionSpec, build_plan, _is_sm103, _is_supported_row_major, touching `GLM52ProjectionSpec, build_plan, _is_sm103`.
- Code diff details:
  - `vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py` added +199/-0 (199 lines); hunks: -0,0 +1,199; symbols: GLM52ProjectionSpec, build_plan, _is_sm103, _is_supported_row_major
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py
@@ -0,0 +1,199 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""GLM-5.2 decode GEMM selection for unquantized BF16 on SM103."""
+from __future__ import annotations
+from dataclasses import dataclass
+from typing import Literal
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py` added +199/-0
- Risk and verification: The diff ships test coverage in `tests/kernels/test_bf16_skinny_gemm.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #51015 - [CI] Stabilize GLM-5.2 PCP evaluation

- Link: https://github.com/vllm-project/vllm/pull/51015
- Status/date: merged / 2026-08-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/evals/gsm8k/configs/GLM-5.2-NVFP4-TP1-PCP4-EP.yaml`; associated commits `a5149b2feeb7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-0, 7 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/evals/gsm8k/configs/GLM-5.2-NVFP4-TP1-PCP4-EP.yaml` modified +1/-0 (1 lines); hunks: -13,5 +13,6 @@ server_args: >-.
- Code diff details:
  - `tests/evals/gsm8k/configs/GLM-5.2-NVFP4-TP1-PCP4-EP.yaml` modified +1/-0 (1 lines); hunks: -13,5 +13,6 @@ server_args: >-
- Key code excerpts:

```diff
diff -- tests/evals/gsm8k/configs/GLM-5.2-NVFP4-TP1-PCP4-EP.yaml
@@ -13,5 +13,6 @@ server_args: >-
+  PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True"
```

- Extracted files (not manually reviewed):
  - tests: `tests/evals/gsm8k/configs/GLM-5.2-NVFP4-TP1-PCP4-EP.yaml` modified +1/-0
- Risk and verification: The diff ships test coverage in `tests/evals/gsm8k/configs/GLM-5.2-NVFP4-TP1-PCP4-EP.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #53785 - [Attention] Enable dense and masked MHA for GLM-5

- Link: https://github.com/vllm-project/vllm/pull/53785
- Status/date: merged / 2026-08-27
- Trace source: `git log --name-only -- <model-files>` found it through `benchmarks/attention_benchmarks/configs/mla_sparse_masked_mha_vs_mqa_glm5.yaml`; associated commits `de9250ac9e9b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +527/-74, 846 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `benchmarks/attention_benchmarks/configs/mla_sparse_masked_mha_vs_mqa_glm5.yaml` added +59/-0 (59 lines); hunks: -0,0 +1,59.
- Code diff details:
  - `benchmarks/attention_benchmarks/configs/mla_sparse_masked_mha_vs_mqa_glm5.yaml` added +59/-0 (59 lines); hunks: -0,0 +1,59
- Key code excerpts:

```diff
diff -- benchmarks/attention_benchmarks/configs/mla_sparse_masked_mha_vs_mqa_glm5.yaml
@@ -0,0 +1,59 @@
+mode: mha_vs_mqa
+model:
+  name: "glm-5.x"
+  num_layers: 78
+  num_q_heads: 64
+  num_kv_heads: 1
```

- Extracted files (not manually reviewed):
  - runtime: `benchmarks/attention_benchmarks/configs/mla_sparse_masked_mha_vs_mqa_glm5.yaml` added +59/-0
- Risk and verification: The diff ships test coverage in `tests/model_executor/layers/test_mla_short_prefill_indexer.py`, `tests/v1/attention/test_mla_backends.py`, `tests/v1/attention/test_sparse_mla_backends.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #53906 - [Model] add GLM-5.3-Flash support

- Link: https://github.com/vllm-project/vllm/pull/53906
- Status/date: merged / 2026-09-03
- Trace source: `git log --name-only -- <model-files>` found it through `tests/v1/attention/test_rocm_glm5next_sparse.py`, `vllm/models/glm5next/__init__.py`, `vllm/models/glm5next/amd/__init__.py`, `vllm/models/glm5next/amd/ops/__init__.py`, `vllm/models/glm5next/amd/ops/kpool_compress.py` and 15 files; associated commits `98ed0856f31f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 94 files, +17926/-265, 19713 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/amd/ops/third_party/kda/kernels.py` added +1362/-0 (1362 lines); hunks: -0,0 +1,1362; symbols: fused_recurrent_kda_fwd, fused_recurrent_kda, chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_inter, chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra, touching `fused_recurrent_kda_fwd, fused_recurrent_kda, chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_inter`; `vllm/models/glm5next/nvidia/ops/third_party/kda/kernels.py` added +1362/-0 (1362 lines); hunks: -0,0 +1,1362; symbols: fused_recurrent_kda_fwd, fused_recurrent_kda, chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_inter, chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra, touching `fused_recurrent_kda_fwd, fused_recurrent_kda, chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_inter`; `vllm/models/glm5next/nvidia/ops/kpool_compress.py` added +891/-0 (891 lines); hunks: -0,0 +1,891; symbols: _hadamard128_stage, _hadamard128, _fwht_stage, _fwht_quant_kernel, touching `_hadamard128_stage, _hadamard128, _fwht_stage`; `vllm/models/glm5next/amd/ops/kpool_compress.py` added +890/-0 (890 lines); hunks: -0,0 +1,890; symbols: _cache_k_offset, _hadamard128_stage, _hadamard128, compute_pooled_write_locs, touching `_cache_k_offset, _hadamard128_stage, _hadamard128`.
- Code diff details:
  - `vllm/models/glm5next/amd/ops/third_party/kda/kernels.py` added +1362/-0 (1362 lines); hunks: -0,0 +1,1362; symbols: fused_recurrent_kda_fwd, fused_recurrent_kda, chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_inter, chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra
  - `vllm/models/glm5next/nvidia/ops/third_party/kda/kernels.py` added +1362/-0 (1362 lines); hunks: -0,0 +1,1362; symbols: fused_recurrent_kda_fwd, fused_recurrent_kda, chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_inter, chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra
  - `vllm/models/glm5next/nvidia/ops/kpool_compress.py` added +891/-0 (891 lines); hunks: -0,0 +1,891; symbols: _hadamard128_stage, _hadamard128, _fwht_stage, _fwht_quant_kernel
  - `vllm/models/glm5next/amd/ops/kpool_compress.py` added +890/-0 (890 lines); hunks: -0,0 +1,890; symbols: _cache_k_offset, _hadamard128_stage, _hadamard128, compute_pooled_write_locs
  - `vllm/models/glm5next/amd/ops/third_party/kda/fused_recurrent.py` added +656/-0 (656 lines); hunks: -0,0 +1,656; symbols: fused_recurrent_gated_delta_rule_fwd_kernel, fused_recurrent_gated_delta_rule_fwd, fused_recurrent_gated_delta_rule_packed_decode_kernel, fused_recurrent_gated_delta_rule_packed_decode
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/amd/ops/third_party/kda/kernels.py
@@ -0,0 +1,1362 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
+# mypy: ignore-errors
+#
+# This file contains code copied from the flash-linear-attention project.
diff -- vllm/models/glm5next/nvidia/ops/third_party/kda/kernels.py
@@ -0,0 +1,1362 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
+# mypy: ignore-errors
+#
+# This file contains code copied from the flash-linear-attention project.
diff -- vllm/models/glm5next/nvidia/ops/kpool_compress.py
@@ -0,0 +1,891 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/amd/ops/third_party/kda/kernels.py` added +1362/-0; `vllm/models/glm5next/nvidia/ops/third_party/kda/kernels.py` added +1362/-0; `vllm/models/glm5next/nvidia/ops/kpool_compress.py` added +891/-0; `vllm/models/glm5next/amd/ops/kpool_compress.py` added +890/-0; `vllm/models/glm5next/amd/ops/third_party/kda/fused_recurrent.py` added +656/-0; `vllm/models/glm5next/nvidia/ops/third_party/kda/fused_recurrent.py` added +656/-0
- Risk and verification: The diff ships test coverage in `tests/kernels/attention/test_flashinfer_mla_decode.py`, `tests/kernels/attention/test_rocm_aiter_mla_sparse_metadata_sync.py`, `tests/kernels/mamba/test_gdn_prefill_flashinfer.py`, `tests/kernels/test_kpool_decode_update_batched.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #55214 - [Bugfix][Docs] Package glm5next nvidia subtree and fix its docstrings

- Link: https://github.com/vllm-project/vllm/pull/55214
- Status/date: merged / 2026-09-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/amd/ops/kpool_compress.py`, `vllm/models/glm5next/nvidia/__init__.py`, `vllm/models/glm5next/nvidia/ops/__init__.py`, `vllm/models/glm5next/nvidia/ops/kpool_compress.py`; associated commits `78300cdabffb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +12/-4, 34 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/amd/ops/kpool_compress.py` modified +4/-2 (6 lines); hunks: -631,9 +631,11 @@ def kpool_decode_update_and_maybe_write_cache_batched(; symbols: kpool_decode_update_and_maybe_write_cache_batched, touching `kpool_decode_update_and_maybe_write_cache_batched`; `vllm/models/glm5next/nvidia/ops/kpool_compress.py` modified +4/-2 (6 lines); hunks: -637,9 +637,11 @@ def kpool_decode_update_and_maybe_write_cache_batched(; symbols: kpool_decode_update_and_maybe_write_cache_batched, touching `kpool_decode_update_and_maybe_write_cache_batched`; `vllm/models/glm5next/nvidia/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2; `vllm/models/glm5next/nvidia/ops/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2.
- Code diff details:
  - `vllm/models/glm5next/amd/ops/kpool_compress.py` modified +4/-2 (6 lines); hunks: -631,9 +631,11 @@ def kpool_decode_update_and_maybe_write_cache_batched(; symbols: kpool_decode_update_and_maybe_write_cache_batched
  - `vllm/models/glm5next/nvidia/ops/kpool_compress.py` modified +4/-2 (6 lines); hunks: -637,9 +637,11 @@ def kpool_decode_update_and_maybe_write_cache_batched(; symbols: kpool_decode_update_and_maybe_write_cache_batched
  - `vllm/models/glm5next/nvidia/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2
  - `vllm/models/glm5next/nvidia/ops/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/amd/ops/kpool_compress.py
@@ -631,9 +631,11 @@ def kpool_decode_update_and_maybe_write_cache_batched(
-        key / slot_score: ``[num_requests, next_n, head_dim]`` bf16.
+        key: ``[num_requests, next_n, head_dim]`` bf16.
+        slot_score: ``[num_requests, next_n, head_dim]`` bf16.
-        slot_mapping / positions: ``[num_requests, next_n]`` int32.
+        slot_mapping: ``[num_requests, next_n]`` int32.
+        positions: ``[num_requests, next_n]`` int32.
diff -- vllm/models/glm5next/nvidia/ops/kpool_compress.py
@@ -637,9 +637,11 @@ def kpool_decode_update_and_maybe_write_cache_batched(
-        key / slot_score: ``[num_requests, next_n, head_dim]`` bf16.
+        key: ``[num_requests, next_n, head_dim]`` bf16.
+        slot_score: ``[num_requests, next_n, head_dim]`` bf16.
-        slot_mapping / positions: ``[num_requests, next_n]`` int32.
+        slot_mapping: ``[num_requests, next_n]`` int32.
+        positions: ``[num_requests, next_n]`` int32.
diff -- vllm/models/glm5next/nvidia/__init__.py
@@ -0,0 +1,2 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/amd/ops/kpool_compress.py` modified +4/-2; `vllm/models/glm5next/nvidia/ops/kpool_compress.py` modified +4/-2; `vllm/models/glm5next/nvidia/__init__.py` added +2/-0; `vllm/models/glm5next/nvidia/ops/__init__.py` added +2/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/glm5next/amd/ops/kpool_compress.py`, `vllm/models/glm5next/nvidia/__init__.py`, `vllm/models/glm5next/nvidia/ops/__init__.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #55736 - [Perf][GLM-5.3-Flash] Decode hot-path cleanups: strided KDA recurrent inputs, NoPE MQA query without concat, no duplicate router GEMM

- Link: https://github.com/vllm-project/vllm/pull/55736
- Status/date: merged / 2026-09-10
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/glm5next/__init__.py`, `tests/models/glm5next/test_kda_recurrent.py`, `vllm/models/glm5next/nvidia/ops/third_party/kda/fused_recurrent.py`, `vllm/models/glm5next/nvidia/ops/third_party/kda/kernels.py`; associated commits `1768273c13d8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +268/-27, 399 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/glm5next/test_kda_recurrent.py` added +186/-0 (186 lines); hunks: -0,0 +1,186; symbols: naive_recurrent_kda, make_inputs, run_kernel, test_fused_recurrent_kda_matches_reference, touching `naive_recurrent_kda, make_inputs, run_kernel`; `vllm/models/glm5next/nvidia/ops/third_party/kda/fused_recurrent.py` modified +35/-9 (44 lines); hunks: -15,6 +15,23; -52,6 +69,11 @@ def fused_recurrent_gated_delta_rule_fwd_kernel(; symbols: token_stride, fused_recurrent_gated_delta_rule_fwd_kernel, fused_recurrent_gated_delta_rule_fwd, touching `token_stride, fused_recurrent_gated_delta_rule_fwd_kernel, fused_recurrent_gated_delta_rule_fwd`; `vllm/models/glm5next/nvidia/ops/third_party/kda/kernels.py` modified +16/-6 (22 lines); hunks: -24,7 +24,10; -70,7 +73,7 @@ def fused_recurrent_kda_fwd(; symbols: fused_recurrent_kda_fwd, fused_recurrent_kda, touching `fused_recurrent_kda_fwd, fused_recurrent_kda`; `tests/models/glm5next/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2.
- Code diff details:
  - `tests/models/glm5next/test_kda_recurrent.py` added +186/-0 (186 lines); hunks: -0,0 +1,186; symbols: naive_recurrent_kda, make_inputs, run_kernel, test_fused_recurrent_kda_matches_reference
  - `vllm/models/glm5next/nvidia/ops/third_party/kda/fused_recurrent.py` modified +35/-9 (44 lines); hunks: -15,6 +15,23; -52,6 +69,11 @@ def fused_recurrent_gated_delta_rule_fwd_kernel(; symbols: token_stride, fused_recurrent_gated_delta_rule_fwd_kernel, fused_recurrent_gated_delta_rule_fwd
  - `vllm/models/glm5next/nvidia/ops/third_party/kda/kernels.py` modified +16/-6 (22 lines); hunks: -24,7 +24,10; -70,7 +73,7 @@ def fused_recurrent_kda_fwd(; symbols: fused_recurrent_kda_fwd, fused_recurrent_kda
  - `tests/models/glm5next/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2
- Key code excerpts:

```diff
diff -- tests/models/glm5next/test_kda_recurrent.py
@@ -0,0 +1,186 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""GLM-5.3-Flash KDA recurrent (decode) kernel.
+The decode path hands the kernel column slices of the merged ``q|k|v`` conv
+output and of the fused ``qkvbfg_a`` projection (beta), so q/k/v/beta are
+token-strided rather than contiguous. The kernel must read them in place,
diff -- vllm/models/glm5next/nvidia/ops/third_party/kda/fused_recurrent.py
@@ -15,6 +15,23 @@
+def token_stride(x: torch.Tensor) -> int:
+    """Token stride (elements) of a ``[B, T, H, D]`` or ``[B, T, H]`` tensor.
+    The recurrent kernel walks tokens with this stride and addresses heads
+    densely inside a token, so each token's ``[H, D]`` (or ``[H]``) block must
+    be contiguous, tokens must not overlap, and with ``B > 1`` sequence ``n``
+    must start at token ``n * T`` (dense batch). Column slices of a wider
diff -- vllm/models/glm5next/nvidia/ops/third_party/kda/kernels.py
@@ -24,7 +24,10 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/glm5next/test_kda_recurrent.py` added +186/-0; `tests/models/glm5next/__init__.py` added +2/-0
  - runtime: `vllm/models/glm5next/nvidia/ops/third_party/kda/fused_recurrent.py` modified +35/-9; `vllm/models/glm5next/nvidia/ops/third_party/kda/kernels.py` modified +16/-6
- Risk and verification: The diff ships test coverage in `tests/models/glm5next/__init__.py`, `tests/models/glm5next/test_kda_recurrent.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #55239 - [ROCm][Bugfix] Route GLM-5.3-Flash MTP through ragged sparse MLA

- Link: https://github.com/vllm-project/vllm/pull/55239
- Status/date: merged / 2026-09-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/v1/attention/test_rocm_glm5next_sparse.py`; associated commits `828f4f19b4d8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +11/-5, 40 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/v1/attention/test_rocm_glm5next_sparse.py` modified +4/-1 (5 lines); hunks: -76,7 +76,9 @@ def test_fit_kpool_indices_rejects_narrow_input():; -88,6 +90,7 @@ def test_rocm_sparse_triton_route(; symbols: test_fit_kpool_indices_rejects_narrow_input, test_rocm_sparse_triton_route, touching `test_fit_kpool_indices_rejects_narrow_input, test_rocm_sparse_triton_route`; `vllm/v1/attention/backends/mla/rocm_aiter_mla_sparse.py` modified +7/-4 (11 lines); hunks: -53,13 +53,16 @@ def _use_rocm_sparse_triton(; symbols: _use_rocm_sparse_triton, touching `_use_rocm_sparse_triton`.
- Code diff details:
  - `tests/v1/attention/test_rocm_glm5next_sparse.py` modified +4/-1 (5 lines); hunks: -76,7 +76,9 @@ def test_fit_kpool_indices_rejects_narrow_input():; -88,6 +90,7 @@ def test_rocm_sparse_triton_route(; symbols: test_fit_kpool_indices_rejects_narrow_input, test_rocm_sparse_triton_route
  - `vllm/v1/attention/backends/mla/rocm_aiter_mla_sparse.py` modified +7/-4 (11 lines); hunks: -53,13 +53,16 @@ def _use_rocm_sparse_triton(; symbols: _use_rocm_sparse_triton
- Key code excerpts:

```diff
diff -- tests/v1/attention/test_rocm_glm5next_sparse.py
@@ -76,7 +76,9 @@ def test_fit_kpool_indices_rejects_narrow_input():
-        ("auto", 512, 0, 2, 4, 2, False),
+        ("auto", 512, 0, 2, 4, 2, True),
+        ("auto", 512, 0, 2, 12, 6, True),
+        ("auto", 512, 0, 0, 0, 0, False),
@@ -88,6 +90,7 @@ def test_rocm_sparse_triton_route(
+    """Validate Triton routing for prefill, decode, and MTP verification."""
diff -- vllm/v1/attention/backends/mla/rocm_aiter_mla_sparse.py
@@ -53,13 +53,16 @@ def _use_rocm_sparse_triton(
-    """Select the rope-free BF16 path not supported by AITER sparse MLA."""
-    plain_decode = num_decode_tokens == num_decodes
+    """Select the rope-free BF16 path not supported by AITER sparse MLA.
+    The ragged Triton kernel indexes metadata per query token, so multi-token
+    speculative verification rows have the same capability requirements as
+    plain decode rows.
```

- Extracted files (not manually reviewed):
  - tests: `tests/v1/attention/test_rocm_glm5next_sparse.py` modified +4/-1
  - runtime: `vllm/v1/attention/backends/mla/rocm_aiter_mla_sparse.py` modified +7/-4
- Risk and verification: The diff ships test coverage in `tests/v1/attention/test_rocm_glm5next_sparse.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #55358 - [Refactor][GLM-5.3-Flash] Move sparse_attn_indexer_kpool into the model folder and split AMD/NVIDIA

- Link: https://github.com/vllm-project/vllm/pull/55358
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/amd/sparse_indexer.py`, `vllm/models/glm5next/common/attention.py`, `vllm/models/glm5next/common/sparse_indexer.py`, `vllm/models/glm5next/nvidia/sparse_indexer.py`, `vllm/models/glm5next/sparse_indexer.py`; associated commits `4fe9e6f6e564`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +1008/-398, 1532 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/amd/sparse_indexer.py` added +729/-0 (729 lines); hunks: -0,0 +1,729; symbols: _kpool_compress_insert, sparse_attn_indexer_kpool, SparseAttnIndexerKpool, __init__, touching `_kpool_compress_insert, sparse_attn_indexer_kpool, SparseAttnIndexerKpool`; `vllm/models/glm5next/nvidia/sparse_indexer.py` renamed +76/-391 (467 lines); hunks: -2,30 +2,29; -36,16 +35,9; symbols: _kpool_compress_insert, _build_decode_scatter_indices, _scatter_decode_tokens_by_request, _decode_topk_seq_lens, touching `_kpool_compress_insert, _build_decode_scatter_indices, _scatter_decode_tokens_by_request`; `vllm/models/glm5next/common/sparse_indexer.py` added +170/-0 (170 lines); hunks: -0,0 +1,170; symbols: _build_decode_scatter_indices, _scatter_decode_tokens_by_request, _decode_topk_seq_lens, _fill_causal_indices, touching `_build_decode_scatter_indices, _scatter_decode_tokens_by_request, _decode_topk_seq_lens`; `vllm/models/glm5next/sparse_indexer.py` added +22/-0 (22 lines); hunks: -0,0 +1,22.
- Code diff details:
  - `vllm/models/glm5next/amd/sparse_indexer.py` added +729/-0 (729 lines); hunks: -0,0 +1,729; symbols: _kpool_compress_insert, sparse_attn_indexer_kpool, SparseAttnIndexerKpool, __init__
  - `vllm/models/glm5next/nvidia/sparse_indexer.py` renamed +76/-391 (467 lines); hunks: -2,30 +2,29; -36,16 +35,9; symbols: _kpool_compress_insert, _build_decode_scatter_indices, _scatter_decode_tokens_by_request, _decode_topk_seq_lens
  - `vllm/models/glm5next/common/sparse_indexer.py` added +170/-0 (170 lines); hunks: -0,0 +1,170; symbols: _build_decode_scatter_indices, _scatter_decode_tokens_by_request, _decode_topk_seq_lens, _fill_causal_indices
  - `vllm/models/glm5next/sparse_indexer.py` added +22/-0 (22 lines); hunks: -0,0 +1,22
  - `vllm/models/glm5next/common/attention.py` modified +1/-1 (2 lines); hunks: -23,14 +23,14
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/amd/sparse_indexer.py
@@ -0,0 +1,729 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Custom Sparse Attention Indexer layers."""
+import torch
+import vllm.envs as envs
+from vllm import _custom_ops  # noqa: F401  # registers the torch.ops._C kernels
diff -- vllm/models/glm5next/nvidia/sparse_indexer.py
@@ -2,30 +2,29 @@
-from typing import TYPE_CHECKING
-from vllm._aiter_ops import rocm_aiter_ops
+from vllm.models.glm5next.common.sparse_indexer import (
+    RADIX_TOPK_WORKSPACE_SIZE,
+    _build_decode_scatter_indices,
+    _decode_topk_seq_lens,
diff -- vllm/models/glm5next/common/sparse_indexer.py
@@ -0,0 +1,170 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/amd/sparse_indexer.py` added +729/-0; `vllm/models/glm5next/nvidia/sparse_indexer.py` renamed +76/-391; `vllm/models/glm5next/common/sparse_indexer.py` added +170/-0; `vllm/models/glm5next/sparse_indexer.py` added +22/-0; `vllm/models/glm5next/common/attention.py` modified +1/-1
- Risk and verification: The diff ships test coverage in `tests/v1/attention/test_sparse_indexer_decode_seq_lens.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #56176 - [ROCm] [Bugfix] Enable Load and Inference of GLM-5.3-Flash Quark MXFP4 Checkpoint

- Link: https://github.com/vllm-project/vllm/pull/56176
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/__init__.py`, `vllm/models/glm5next/common/__init__.py`, `vllm/models/glm5next/common/attention.py`, `vllm/models/glm5next/common/kda.py`, `vllm/models/glm5next/common/model.py` and 7 files; associated commits `c8d1cf077a78`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +164/-4, 208 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/common/model.py` renamed +14/-1 (15 lines); hunks: -1036,6 +1036,17 @@ class Glm5NextForConditionalGeneration(; -1259,7 +1270,9 @@ def _try_load_fp8_attn_proj(; symbols: Glm5NextForConditionalGeneration, _try_load_fp8_attn_proj, touching `Glm5NextForConditionalGeneration, _try_load_fp8_attn_proj`; `vllm/models/glm5next/__init__.py` modified +2/-2 (4 lines); hunks: -6,8 +6,8; `vllm/models/glm5next/common/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2; `vllm/models/glm5next/common/mtp.py` renamed +1/-1 (2 lines); hunks: -22,6 +22,7; -33,7 +34,6; symbols: Glm5NextMultiTokenPredictorLayer, touching `Glm5NextMultiTokenPredictorLayer`.
- Code diff details:
  - `vllm/models/glm5next/common/model.py` renamed +14/-1 (15 lines); hunks: -1036,6 +1036,17 @@ class Glm5NextForConditionalGeneration(; -1259,7 +1270,9 @@ def _try_load_fp8_attn_proj(; symbols: Glm5NextForConditionalGeneration, _try_load_fp8_attn_proj
  - `vllm/models/glm5next/__init__.py` modified +2/-2 (4 lines); hunks: -6,8 +6,8
  - `vllm/models/glm5next/common/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2
  - `vllm/models/glm5next/common/mtp.py` renamed +1/-1 (2 lines); hunks: -22,6 +22,7; -33,7 +34,6; symbols: Glm5NextMultiTokenPredictorLayer
  - `vllm/models/glm5next/common/attention.py` renamed +0/-0 (0 lines)
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/common/model.py
@@ -1036,6 +1036,17 @@ class Glm5NextForConditionalGeneration(
+    # GLM-5.3-Flash stores the dense-MLP gate/up as separate tensors (like
+    # ``Glm4vMoeForConditionalGeneration``, ``glm4_moe`` and ``deepseek_v2``),
+    # so the fused ``gate_up_proj`` must expand to its real shard names for
+    # per-layer quant-scheme resolution. The identity ``gate_up_proj`` entry
+    # inherited from ``Glm4vForConditionalGeneration`` (pre-fused gate_up_proj)
+    # would otherwise route the module to ``global_quant_config`` and mismatch
diff -- vllm/models/glm5next/__init__.py
@@ -6,8 +6,8 @@
-from .nvidia.model import Glm5NextForCausalLM, Glm5NextForConditionalGeneration
-from .nvidia.mtp import Glm5NextMTP
+from .common.model import Glm5NextForCausalLM, Glm5NextForConditionalGeneration
+from .common.mtp import Glm5NextMTP
diff -- vllm/models/glm5next/common/__init__.py
@@ -0,0 +1,2 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/common/model.py` renamed +14/-1; `vllm/models/glm5next/__init__.py` modified +2/-2; `vllm/models/glm5next/common/__init__.py` added +2/-0; `vllm/models/glm5next/common/mtp.py` renamed +1/-1; `vllm/models/glm5next/common/attention.py` renamed +0/-0; `vllm/models/glm5next/common/kda.py` renamed +0/-0
- Risk and verification: The diff ships test coverage in `tests/quantization/test_quark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57327 - [Perf][GLM5.3-Flash] Use cooperative top-k for small GLM decode batches

- Link: https://github.com/vllm-project/vllm/pull/57327
- Status/date: merged / 2026-09-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/glm5next/test_sparse_indexer_topk_dispatch.py`, `vllm/models/glm5next/nvidia/sparse_indexer.py`; associated commits `2bbdfcfcfea7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +63/-1, 79 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/glm5next/test_sparse_indexer_topk_dispatch.py` added +41/-0 (41 lines); hunks: -0,0 +1,41; symbols: test_cooperative_topk_is_selected_for_supported_batch, test_cooperative_topk_falls_back_on_unsupported_batch, touching `test_cooperative_topk_is_selected_for_supported_batch, test_cooperative_topk_falls_back_on_unsupported_batch`; `vllm/models/glm5next/nvidia/sparse_indexer.py` modified +22/-1 (23 lines); hunks: -38,6 +38,22; -573,7 +589,12 @@ def sparse_attn_indexer_kpool(; symbols: _use_cooperative_topk, sparse_attn_indexer_kpool, touching `_use_cooperative_topk, sparse_attn_indexer_kpool`.
- Code diff details:
  - `tests/models/glm5next/test_sparse_indexer_topk_dispatch.py` added +41/-0 (41 lines); hunks: -0,0 +1,41; symbols: test_cooperative_topk_is_selected_for_supported_batch, test_cooperative_topk_falls_back_on_unsupported_batch
  - `vllm/models/glm5next/nvidia/sparse_indexer.py` modified +22/-1 (23 lines); hunks: -38,6 +38,22; -573,7 +589,12 @@ def sparse_attn_indexer_kpool(; symbols: _use_cooperative_topk, sparse_attn_indexer_kpool
- Key code excerpts:

```diff
diff -- tests/models/glm5next/test_sparse_indexer_topk_dispatch.py
@@ -0,0 +1,41 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Focused unit tests for the GLM decode top-k dispatch."""
+import pytest
+import torch
+from vllm.models.glm5next.nvidia.sparse_indexer import _use_cooperative_topk
diff -- vllm/models/glm5next/nvidia/sparse_indexer.py
@@ -38,6 +38,22 @@
+def _use_cooperative_topk(
+    logits: torch.Tensor,
+    select_k: int,
+    num_rows: int,
+) -> bool:
+    return (
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/glm5next/test_sparse_indexer_topk_dispatch.py` added +41/-0
  - runtime: `vllm/models/glm5next/nvidia/sparse_indexer.py` modified +22/-1
- Risk and verification: The diff ships test coverage in `tests/models/glm5next/test_sparse_indexer_topk_dispatch.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57425 - [Bugfix][ROCm] Alias SparseAttnIndexerKpool.forward_cuda to forward_native (GLM-5.3-Flash boot crash)

- Link: https://github.com/vllm-project/vllm/pull/57425
- Status/date: merged / 2026-09-18
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/amd/sparse_indexer.py`; associated commits `d12c2768530a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +24/-1, 36 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/amd/sparse_indexer.py` modified +24/-1 (25 lines); hunks: -665,7 +665,7 @@ def __init__(; -727,3 +727,26 @@ def forward_native(; symbols: __init__, forward_native, forward_hip, touching `__init__, forward_native, forward_hip`.
- Code diff details:
  - `vllm/models/glm5next/amd/sparse_indexer.py` modified +24/-1 (25 lines); hunks: -665,7 +665,7 @@ def __init__(; -727,3 +727,26 @@ def forward_native(; symbols: __init__, forward_native, forward_hip
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/amd/sparse_indexer.py
@@ -665,7 +665,7 @@ def __init__(
-    def forward_native(
+    def forward_hip(
@@ -727,3 +727,26 @@ def forward_native(
+    def forward_native(
+        self,
+        hidden_states: torch.Tensor,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/amd/sparse_indexer.py` modified +24/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/glm5next/amd/sparse_indexer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #57701 - [GLM5.3 Perf] Size the GLM-5 sparse indexer decode workspace, 3072 MiB GPU memory saved

- Link: https://github.com/vllm-project/vllm/pull/57701
- Status/date: merged / 2026-09-19
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/amd/sparse_indexer.py`, `vllm/models/glm5next/common/attention.py`, `vllm/models/glm5next/nvidia/sparse_indexer.py`; associated commits `36fa72d2d0d2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +17/-17, 153 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/amd/sparse_indexer.py` modified +8/-8 (16 lines); hunks: -100,7 +100,7 @@ def sparse_attn_indexer_kpool(; -136,7 +136,7 @@ def sparse_attn_indexer_kpool(; symbols: sparse_attn_indexer_kpool, __init__, touching `sparse_attn_indexer_kpool, __init__`; `vllm/models/glm5next/nvidia/sparse_indexer.py` modified +7/-7 (14 lines); hunks: -117,7 +117,7 @@ def sparse_attn_indexer_kpool(; -153,7 +153,7 @@ def sparse_attn_indexer_kpool(; symbols: sparse_attn_indexer_kpool, __init__, touching `sparse_attn_indexer_kpool, __init__`; `vllm/models/glm5next/common/attention.py` modified +2/-2 (4 lines); hunks: -296,7 +296,7 @@ def __init__(; -307,7 +307,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/models/glm5next/amd/sparse_indexer.py` modified +8/-8 (16 lines); hunks: -100,7 +100,7 @@ def sparse_attn_indexer_kpool(; -136,7 +136,7 @@ def sparse_attn_indexer_kpool(; symbols: sparse_attn_indexer_kpool, __init__
  - `vllm/models/glm5next/nvidia/sparse_indexer.py` modified +7/-7 (14 lines); hunks: -117,7 +117,7 @@ def sparse_attn_indexer_kpool(; -153,7 +153,7 @@ def sparse_attn_indexer_kpool(; symbols: sparse_attn_indexer_kpool, __init__
  - `vllm/models/glm5next/common/attention.py` modified +2/-2 (4 lines); hunks: -296,7 +296,7 @@ def __init__(; -307,7 +307,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/amd/sparse_indexer.py
@@ -100,7 +100,7 @@ def sparse_attn_indexer_kpool(
-    max_model_len: int,
+    max_pool_len: int,
@@ -136,7 +136,7 @@ def sparse_attn_indexer_kpool(
-        # whose shape is [B * next_n, max_model_len]. This profiling branch
+        # whose shape is [B * next_n, max_pool_len]. This profiling branch
@@ -152,7 +152,7 @@ def sparse_attn_indexer_kpool(
diff -- vllm/models/glm5next/nvidia/sparse_indexer.py
@@ -117,7 +117,7 @@ def sparse_attn_indexer_kpool(
-    max_model_len: int,
+    max_pool_len: int,
@@ -153,7 +153,7 @@ def sparse_attn_indexer_kpool(
-        # whose shape is [B * next_n, max_model_len]. This profiling branch
+        # whose shape is [B * next_n, max_pool_len]. This profiling branch
@@ -169,7 +169,7 @@ def sparse_attn_indexer_kpool(
diff -- vllm/models/glm5next/common/attention.py
@@ -296,7 +296,7 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/amd/sparse_indexer.py` modified +8/-8; `vllm/models/glm5next/nvidia/sparse_indexer.py` modified +7/-7; `vllm/models/glm5next/common/attention.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/models/glm5next/amd/sparse_indexer.py`, `vllm/models/glm5next/common/attention.py`, `vllm/models/glm5next/nvidia/sparse_indexer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #57477 - [Bugfix][GLM-5.3-Flash] Address kpool tail blocks by the padded indexer stride in the NVIDIA prefill seed kernel

- Link: https://github.com/vllm-project/vllm/pull/57477
- Status/date: merged / 2026-09-20
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/nvidia/ops/kpool_compress.py`; associated commits `db1bfdd4fb0d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +23/-5, 73 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/nvidia/ops/kpool_compress.py` modified +13/-2 (15 lines); hunks: -383,6 +383,8 @@ def _kpool_tail_seed_kernel(; -393,6 +395,11 @@ def _kpool_tail_seed_kernel(; symbols: _kpool_tail_seed_kernel, kpool_seed_tail_cache, touching `_kpool_tail_seed_kernel, kpool_seed_tail_cache`.
- Code diff details:
  - `vllm/models/glm5next/nvidia/ops/kpool_compress.py` modified +13/-2 (15 lines); hunks: -383,6 +383,8 @@ def _kpool_tail_seed_kernel(; -393,6 +395,11 @@ def _kpool_tail_seed_kernel(; symbols: _kpool_tail_seed_kernel, kpool_seed_tail_cache
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/nvidia/ops/kpool_compress.py
@@ -383,6 +383,8 @@ def _kpool_tail_seed_kernel(
+    TAIL_BLOCK_ELEMS: tl.constexpr,
+    KPOOL_HEAD: tl.constexpr,
@@ -393,6 +395,11 @@ def _kpool_tail_seed_kernel(
+    The tail cache aliases the indexer cache with the indexer's (padded) block
+    stride, so blocks are addressed through ``TAIL_BLOCK_ELEMS`` /
+    ``KPOOL_HEAD`` (``tail.stride(0)`` / ``tail.stride(1)``), never as a dense
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/nvidia/ops/kpool_compress.py` modified +13/-2
- Risk and verification: The diff ships test coverage in `tests/kernels/test_kpool_decode_update_batched.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57546 - [GLM-5.3-Flash] Route kpool indexer top-k through the shared SparseIndexerTopk dispatcher

- Link: https://github.com/vllm-project/vllm/pull/57546
- Status/date: merged / 2026-09-20
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/glm5next/test_sparse_indexer_topk_dispatch.py`, `vllm/models/glm5next/nvidia/sparse_indexer.py`; associated commits `bf01fc4a313c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +94/-83, 277 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/nvidia/sparse_indexer.py` modified +20/-44 (64 lines); hunks: -10,6 +10,7; -39,21 +40,6; symbols: _use_cooperative_topk, sparse_attn_indexer_kpool, __init__, forward_cuda, touching `_use_cooperative_topk, sparse_attn_indexer_kpool, __init__`; `tests/models/glm5next/test_sparse_indexer_topk_dispatch.py` modified +28/-26 (54 lines); hunks: -1,41 +1,43; symbols: test_cooperative_topk_is_selected_for_supported_batch, _require_deep_gemm, test_cooperative_topk_falls_back_on_unsupported_batch, test_kpool_indexer_dispatches_through_shared_topk_backend, touching `test_cooperative_topk_is_selected_for_supported_batch, _require_deep_gemm, test_cooperative_topk_falls_back_on_unsupported_batch`.
- Code diff details:
  - `vllm/models/glm5next/nvidia/sparse_indexer.py` modified +20/-44 (64 lines); hunks: -10,6 +10,7; -39,21 +40,6; symbols: _use_cooperative_topk, sparse_attn_indexer_kpool, __init__, forward_cuda
  - `tests/models/glm5next/test_sparse_indexer_topk_dispatch.py` modified +28/-26 (54 lines); hunks: -1,41 +1,43; symbols: test_cooperative_topk_is_selected_for_supported_batch, _require_deep_gemm, test_cooperative_topk_falls_back_on_unsupported_batch, test_kpool_indexer_dispatches_through_shared_topk_backend
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/nvidia/sparse_indexer.py
@@ -10,6 +10,7 @@
+from vllm.model_executor.layers.indexer_topk import get_indexer_topk
@@ -39,21 +40,6 @@
-def _use_cooperative_topk(
-    logits: torch.Tensor,
-    select_k: int,
-    num_rows: int,
diff -- tests/models/glm5next/test_sparse_indexer_topk_dispatch.py
@@ -1,41 +1,43 @@
-"""Focused unit tests for the GLM decode top-k dispatch."""
+"""Tests for the GLM kpool indexer's top-k backend wiring."""
-from vllm.models.glm5next.nvidia.sparse_indexer import _use_cooperative_topk
+from vllm.config import VllmConfig, set_current_vllm_config
-@pytest.mark.parametrize("num_rows", [1, 64], ids=["1row", "64rows"])
-@torch.inference_mode()
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/nvidia/sparse_indexer.py` modified +20/-44
  - tests: `tests/models/glm5next/test_sparse_indexer_topk_dispatch.py` modified +28/-26
- Risk and verification: The diff ships test coverage in `tests/kernels/test_top_k_per_row.py`, `tests/models/glm5next/test_sparse_indexer_topk_dispatch.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #58061 - [Bugfix][GLM-5.3-Flash] Run the dense MLP layers on the sequence-parallel shard

- Link: https://github.com/vllm-project/vllm/pull/58061
- Status/date: merged / 2026-09-22
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/glm5next/test_sequence_parallel.py`, `vllm/models/glm5next/common/model.py`; associated commits `c9b34fdb2d0c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +115/-0, 123 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/glm5next/test_sequence_parallel.py` added +114/-0 (114 lines); hunks: -0,0 +1,114; symbols: _Attention, __init__, _fake_tensor_parallel_world, _forbidden_all_reduce, touching `_Attention, __init__, _fake_tensor_parallel_world`; `vllm/models/glm5next/common/model.py` modified +1/-0 (1 lines); hunks: -355,6 +355,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tests/models/glm5next/test_sequence_parallel.py` added +114/-0 (114 lines); hunks: -0,0 +1,114; symbols: _Attention, __init__, _fake_tensor_parallel_world, _forbidden_all_reduce
  - `vllm/models/glm5next/common/model.py` modified +1/-0 (1 lines); hunks: -355,6 +355,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- tests/models/glm5next/test_sequence_parallel.py
@@ -0,0 +1,114 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""GLM-5.3-Flash sequence-parallel MoE layout.
+With DP > 1, TP > 1 and expert parallelism, ``Glm5NextModel`` shards the token
+dimension across the TP group once at the model entry and every layer runs its
+MLP on that shard. A module that still does tensor-parallel collectives there
diff -- vllm/models/glm5next/common/model.py
@@ -355,6 +355,7 @@ def __init__(
+                is_sequence_parallel=self.is_sequence_parallel,
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/glm5next/test_sequence_parallel.py` added +114/-0
  - runtime: `vllm/models/glm5next/common/model.py` modified +1/-0
- Risk and verification: The diff ships test coverage in `tests/models/glm5next/test_sequence_parallel.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #55270 - [Bugfix] GLM-5.3-Flash: launch the kpool paged MQA logits in the varlen mode its schedule was built with

- Link: https://github.com/vllm-project/vllm/pull/55270
- Status/date: merged / 2026-09-25
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/nvidia/sparse_indexer.py`; associated commits `39724758e7b7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-0, 8 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/nvidia/sparse_indexer.py` modified +1/-0 (1 lines); hunks: -558,6 +558,7 @@ def sparse_attn_indexer_kpool(; symbols: sparse_attn_indexer_kpool, touching `sparse_attn_indexer_kpool`.
- Code diff details:
  - `vllm/models/glm5next/nvidia/sparse_indexer.py` modified +1/-0 (1 lines); hunks: -558,6 +558,7 @@ def sparse_attn_indexer_kpool(; symbols: sparse_attn_indexer_kpool
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/nvidia/sparse_indexer.py
@@ -558,6 +558,7 @@ def sparse_attn_indexer_kpool(
+            indices=decode_metadata.indices,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/nvidia/sparse_indexer.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/glm5next/nvidia/sparse_indexer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #58454 - [Bugfix][GLM-5.3-Flash] kpool corruption with speculative decoding

- Link: https://github.com/vllm-project/vllm/pull/58454
- Status/date: merged / 2026-09-25
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/amd/ops/kpool_compress.py`, `vllm/models/glm5next/common/attention.py`, `vllm/models/glm5next/nvidia/ops/kpool_compress.py`; associated commits `2617fe938355`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +208/-49, 534 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/amd/ops/kpool_compress.py` modified +18/-16 (34 lines); hunks: -327,37 +327,38 @@ def _kpool_tail_seed_kernel(; -385,6 +386,7 @@ def kpool_seed_tail_cache(; symbols: _kpool_tail_seed_kernel, kpool_seed_tail_cache, _kpool_decode_update_batched_kernel, touching `_kpool_tail_seed_kernel, kpool_seed_tail_cache, _kpool_decode_update_batched_kernel`; `vllm/models/glm5next/nvidia/ops/kpool_compress.py` modified +17/-15 (32 lines); hunks: -387,14 +387,15 @@ def _kpool_tail_seed_kernel(; -405,18 +406,18 @@ def _kpool_tail_seed_kernel(; symbols: _kpool_tail_seed_kernel, kpool_seed_tail_cache, _kpool_decode_update_batched_kernel, touching `_kpool_tail_seed_kernel, kpool_seed_tail_cache, _kpool_decode_update_batched_kernel`; `vllm/models/glm5next/common/attention.py` modified +15/-3 (18 lines); hunks: -34,6 +34,7; -160,7 +161,7 @@ class Glm5NextTailCache(DeepseekV32IndexerCache):; symbols: Glm5NextTailCache, __init__, get_kv_cache_spec, get_attn_backend, touching `Glm5NextTailCache, __init__, get_kv_cache_spec`.
- Code diff details:
  - `vllm/models/glm5next/amd/ops/kpool_compress.py` modified +18/-16 (34 lines); hunks: -327,37 +327,38 @@ def _kpool_tail_seed_kernel(; -385,6 +386,7 @@ def kpool_seed_tail_cache(; symbols: _kpool_tail_seed_kernel, kpool_seed_tail_cache, _kpool_decode_update_batched_kernel
  - `vllm/models/glm5next/nvidia/ops/kpool_compress.py` modified +17/-15 (32 lines); hunks: -387,14 +387,15 @@ def _kpool_tail_seed_kernel(; -405,18 +406,18 @@ def _kpool_tail_seed_kernel(; symbols: _kpool_tail_seed_kernel, kpool_seed_tail_cache, _kpool_decode_update_batched_kernel
  - `vllm/models/glm5next/common/attention.py` modified +15/-3 (18 lines); hunks: -34,6 +34,7; -160,7 +161,7 @@ class Glm5NextTailCache(DeepseekV32IndexerCache):; symbols: Glm5NextTailCache, __init__, get_kv_cache_spec, get_attn_backend
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/amd/ops/kpool_compress.py
@@ -327,37 +327,38 @@ def _kpool_tail_seed_kernel(
+    RING: tl.constexpr,
-    """Copy token ``i``'s raw K + gate into its request's tail block.
+    """Copy token ``i``'s raw K + gate into its request's tail ring.
-    slot < 0). ``tslot = block * KPOOL + pos % KPOOL``; the destination is
-    ``tail[block, {0:K, 1:score}, pos % KPOOL, :]``.
+    slot < 0). ``tslot = block * RING + pos % RING``; the destination is
diff -- vllm/models/glm5next/nvidia/ops/kpool_compress.py
@@ -387,14 +387,15 @@ def _kpool_tail_seed_kernel(
+    RING: tl.constexpr,
-    """Copy token ``i``'s raw K + gate into its request's tail block.
+    """Copy token ``i``'s raw K + gate into its request's tail ring.
-    slot < 0). ``tslot = block * KPOOL + pos % KPOOL``; the destination is
-    ``tail[block, {0:K, 1:score}, pos % KPOOL, :]``.
+    slot < 0). ``tslot = block * RING + pos % RING``; the destination is
diff -- vllm/models/glm5next/common/attention.py
@@ -34,6 +34,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/amd/ops/kpool_compress.py` modified +18/-16; `vllm/models/glm5next/nvidia/ops/kpool_compress.py` modified +17/-15; `vllm/models/glm5next/common/attention.py` modified +15/-3
- Risk and verification: The diff ships test coverage in `tests/kernels/test_kpool_decode_update_batched.py`, `tests/v1/attention/test_kpool_tail_slot_mapping.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #55222 - [Bugfix] GLM-5.3-Flash: fp8 plan dtype on SM90 sparse MLA, and right-size the indexer prefill workspace

- Link: https://github.com/vllm-project/vllm/pull/55222
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/common/attention.py`; associated commits `c37f86e5721f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +84/-19, 206 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/common/attention.py` modified +3/-1 (4 lines); hunks: -312,7 +312,9 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/models/glm5next/common/attention.py` modified +3/-1 (4 lines); hunks: -312,7 +312,9 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/common/attention.py
@@ -312,7 +312,9 @@ def __init__(
-        self.max_total_seq_len = get_max_prefill_buffer_size(vllm_config)
+        self.max_total_seq_len = (
+            get_max_prefill_buffer_size(vllm_config) // self.index_kpool
+        )
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/common/attention.py` modified +3/-1
- Risk and verification: The diff ships test coverage in `tests/v1/attention/test_flashinfer_mla_sparse_sm90.py`, `tests/v1/attention/test_indexer_deepseek_v4_slot_mapping.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #55647 - [Bugfix][GLM-5.3-Flash] Take video placeholder timestamps from the pixel path's frame sampler

- Link: https://github.com/vllm-project/vllm/pull/55647
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_glm5next.py`, `vllm/models/glm5next/common/multimodal.py`; associated commits `65ed0a2642d2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +229/-0, 251 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/processing/test_glm5next.py` added +170/-0 (170 lines); hunks: -0,0 +1,170; symbols: processor, _pixel_path_grid, test_video_placeholders_match_encoder_rows, test_video_placeholders_match_encoder_rows_when_presampled, touching `processor, _pixel_path_grid, test_video_placeholders_match_encoder_rows`; `vllm/models/glm5next/common/multimodal.py` modified +59/-0 (59 lines); hunks: -4,6 +4,7; -42,6 +43,7; symbols: _get_video_max_pixels, _get_video_second_idx_glm46v, _get_vision_info, touching `_get_video_max_pixels, _get_video_second_idx_glm46v, _get_vision_info`.
- Code diff details:
  - `tests/models/multimodal/processing/test_glm5next.py` added +170/-0 (170 lines); hunks: -0,0 +1,170; symbols: processor, _pixel_path_grid, test_video_placeholders_match_encoder_rows, test_video_placeholders_match_encoder_rows_when_presampled
  - `vllm/models/glm5next/common/multimodal.py` modified +59/-0 (59 lines); hunks: -4,6 +4,7; -42,6 +43,7; symbols: _get_video_max_pixels, _get_video_second_idx_glm46v, _get_vision_info
- Key code excerpts:

```diff
diff -- tests/models/multimodal/processing/test_glm5next.py
@@ -0,0 +1,170 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Video placeholder accounting for GLM-5.3-Flash.
+``Glm4vProcessingInfo._construct_video_placeholder`` emits one frame of
+placeholders per timestamp, so the timestamps returned by
+``_get_video_second_idx_glm46v`` decide how many placeholders the prompt gets
diff -- vllm/models/glm5next/common/multimodal.py
@@ -4,6 +4,7 @@
+from typing import Any
@@ -42,6 +43,7 @@
+from vllm.transformers_utils.processors.glm5next import glm_sample_frame_indices
@@ -656,6 +658,63 @@ def _get_video_max_pixels(self) -> int:
+    def _get_video_second_idx_glm46v(
+        self, metadata: dict[str, Any], total_frames: int
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/processing/test_glm5next.py` added +170/-0
  - runtime: `vllm/models/glm5next/common/multimodal.py` modified +59/-0
- Risk and verification: The diff ships test coverage in `tests/models/multimodal/processing/test_glm5next.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #56960 - [Feat][Model] Enable KDA prefill checkpoints for GLM-5.3-Flash

- Link: https://github.com/vllm-project/vllm/pull/56960
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/glm5next/test_kda_recurrent.py`, `vllm/models/glm5next/common/kda.py`; associated commits `3e2a7e74a556`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +307/-11, 478 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/glm5next/test_kda_recurrent.py` modified +167/-0 (167 lines); hunks: -193,3 +193,170 @@ def test_fused_recurrent_kda_rejects_unaddressable_layouts():; symbols: test_fused_recurrent_kda_rejects_unaddressable_layouts, test_prefill_checkpoint_resumes_suffix, run, touching `test_fused_recurrent_kda_rejects_unaddressable_layouts, test_prefill_checkpoint_resumes_suffix, run`; `vllm/models/glm5next/common/kda.py` modified +59/-3 (62 lines); hunks: -2,6 +2,8; -14,7 +16,14; symbols: Glm5NextLinearAttention, get_kv_cache_spec, get_state_dtype, _a_log_weight_loader, touching `Glm5NextLinearAttention, get_kv_cache_spec, get_state_dtype`.
- Code diff details:
  - `tests/models/glm5next/test_kda_recurrent.py` modified +167/-0 (167 lines); hunks: -193,3 +193,170 @@ def test_fused_recurrent_kda_rejects_unaddressable_layouts():; symbols: test_fused_recurrent_kda_rejects_unaddressable_layouts, test_prefill_checkpoint_resumes_suffix, run
  - `vllm/models/glm5next/common/kda.py` modified +59/-3 (62 lines); hunks: -2,6 +2,8; -14,7 +16,14; symbols: Glm5NextLinearAttention, get_kv_cache_spec, get_state_dtype, _a_log_weight_loader
- Key code excerpts:

```diff
diff -- tests/models/glm5next/test_kda_recurrent.py
@@ -193,3 +193,170 @@ def test_fused_recurrent_kda_rejects_unaddressable_layouts():
+@pytest.mark.parametrize("offset", [16, 144, 256])
+@pytest.mark.parametrize("dim_first", [False, True])
+@pytest.mark.parametrize("num_spec", [0, 3])
+@torch.inference_mode()
+def test_prefill_checkpoint_resumes_suffix(monkeypatch, dim_first, num_spec, offset):
+    """Restoring both cached states must reproduce an uninterrupted prefill."""
diff -- vllm/models/glm5next/common/kda.py
@@ -2,6 +2,8 @@
+from dataclasses import replace
@@ -14,7 +16,14 @@
+from vllm.model_executor.layers.mamba.checkpoint import (
+    MambaPrefillCheckpointMetadata,
+)
+from vllm.model_executor.layers.mamba.kda_checkpoint import (
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/glm5next/test_kda_recurrent.py` modified +167/-0
  - runtime: `vllm/models/glm5next/common/kda.py` modified +59/-3
- Risk and verification: The diff ships test coverage in `tests/models/glm5next/test_kda_recurrent.py`, `tests/v1/attention/test_gdn_metadata_builder.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #55389 - [Model] Extend device-side mm normalization to GLM4V/GLM5Next

- Link: https://github.com/vllm-project/vllm/pull/55389
- Status/date: merged / 2026-09-30
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_glm5next.py`, `vllm/models/glm5next/common/model.py`, `vllm/models/glm5next/common/multimodal.py`; associated commits `0a30bc3f9ac3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +114/-10, 279 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/processing/test_glm5next.py` modified +37/-0 (37 lines); hunks: -13,8 +13,12; -168,3 +172,36 @@ def test_video_shorter_than_one_sampling_interval_is_reject...; symbols: test_video_shorter_than_one_sampling_interval_is_rejected, test_mm_device_do_normalize, touching `test_video_shorter_than_one_sampling_interval_is_rejected, test_mm_device_do_normalize`; `vllm/models/glm5next/common/multimodal.py` modified +4/-1 (5 lines); hunks: -19,6 +19,7; -353,6 +354,7 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`; `vllm/models/glm5next/common/model.py` modified +2/-0 (2 lines); hunks: -22,6 +22,7; -1103,6 +1104,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tests/models/multimodal/processing/test_glm5next.py` modified +37/-0 (37 lines); hunks: -13,8 +13,12; -168,3 +172,36 @@ def test_video_shorter_than_one_sampling_interval_is_reject...; symbols: test_video_shorter_than_one_sampling_interval_is_rejected, test_mm_device_do_normalize
  - `vllm/models/glm5next/common/multimodal.py` modified +4/-1 (5 lines); hunks: -19,6 +19,7; -353,6 +354,7 @@ def __init__(; symbols: __init__, forward
  - `vllm/models/glm5next/common/model.py` modified +2/-0 (2 lines); hunks: -22,6 +22,7; -1103,6 +1104,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- Key code excerpts:

```diff
diff -- tests/models/multimodal/processing/test_glm5next.py
@@ -13,8 +13,12 @@
+import torch
+from PIL import Image
+from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
+from vllm.platforms import current_platform
@@ -168,3 +172,36 @@ def test_video_shorter_than_one_sampling_interval_is_rejected(processor):
+@pytest.mark.usefixtures("default_vllm_config")
diff -- vllm/models/glm5next/common/multimodal.py
@@ -19,6 +19,7 @@
+from vllm.model_executor.layers.fusion.mm_input_norm import IdentityInputNorm
@@ -353,6 +354,7 @@ def __init__(
+        input_norm: nn.Module | None = None,
@@ -386,6 +388,7 @@ def __init__(
+        self.input_norm = input_norm if input_norm is not None else IdentityInputNorm()
@@ -566,7 +569,7 @@ def forward(
diff -- vllm/models/glm5next/common/model.py
@@ -22,6 +22,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/processing/test_glm5next.py` modified +37/-0
  - runtime: `vllm/models/glm5next/common/multimodal.py` modified +4/-1; `vllm/models/glm5next/common/model.py` modified +2/-0
- Risk and verification: The diff ships test coverage in `tests/models/multimodal/generation_ppl_test/test_glm.py`, `tests/models/multimodal/processing/test_glm5next.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57979 - [ROCm][Perf][GLM-5.3-Flash] Stride-aware decode KDA

- Link: https://github.com/vllm-project/vllm/pull/57979
- Status/date: merged / 2026-09-30
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/glm5next/test_kda_recurrent.py`, `vllm/models/glm5next/amd/ops/third_party/kda/fused_recurrent.py`, `vllm/models/glm5next/amd/ops/third_party/kda/kernels.py`; associated commits `3627a6a12489`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +54/-19, 159 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/amd/ops/third_party/kda/fused_recurrent.py` modified +35/-9 (44 lines); hunks: -15,6 +15,23; -52,6 +69,11 @@ def fused_recurrent_gated_delta_rule_fwd_kernel(; symbols: token_stride, fused_recurrent_gated_delta_rule_fwd_kernel, fused_recurrent_gated_delta_rule_fwd, touching `token_stride, fused_recurrent_gated_delta_rule_fwd_kernel, fused_recurrent_gated_delta_rule_fwd`; `vllm/models/glm5next/amd/ops/third_party/kda/kernels.py` modified +16/-6 (22 lines); hunks: -24,7 +24,10; -70,7 +73,7 @@ def fused_recurrent_kda_fwd(; symbols: fused_recurrent_kda_fwd, fused_recurrent_kda, touching `fused_recurrent_kda_fwd, fused_recurrent_kda`; `tests/models/glm5next/test_kda_recurrent.py` modified +3/-4 (7 lines); hunks: -5,8 +5,7; -166,8 +165,8 @@ def test_fused_recurrent_kda_strided_inputs_bit_identical_to...; symbols: test_fused_recurrent_kda_strided_inputs_bit_identical_to_contiguous, test_fused_recurrent_kda_rejects_unaddressable_layouts, touching `test_fused_recurrent_kda_strided_inputs_bit_identical_to_contiguous, test_fused_recurrent_kda_rejects_unaddressable_layouts`.
- Code diff details:
  - `vllm/models/glm5next/amd/ops/third_party/kda/fused_recurrent.py` modified +35/-9 (44 lines); hunks: -15,6 +15,23; -52,6 +69,11 @@ def fused_recurrent_gated_delta_rule_fwd_kernel(; symbols: token_stride, fused_recurrent_gated_delta_rule_fwd_kernel, fused_recurrent_gated_delta_rule_fwd
  - `vllm/models/glm5next/amd/ops/third_party/kda/kernels.py` modified +16/-6 (22 lines); hunks: -24,7 +24,10; -70,7 +73,7 @@ def fused_recurrent_kda_fwd(; symbols: fused_recurrent_kda_fwd, fused_recurrent_kda
  - `tests/models/glm5next/test_kda_recurrent.py` modified +3/-4 (7 lines); hunks: -5,8 +5,7; -166,8 +165,8 @@ def test_fused_recurrent_kda_strided_inputs_bit_identical_to...; symbols: test_fused_recurrent_kda_strided_inputs_bit_identical_to_contiguous, test_fused_recurrent_kda_rejects_unaddressable_layouts
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/amd/ops/third_party/kda/fused_recurrent.py
@@ -15,6 +15,23 @@
+def token_stride(x: torch.Tensor) -> int:
+    """Token stride (elements) of a ``[B, T, H, D]`` or ``[B, T, H]`` tensor.
+    The recurrent kernel walks tokens with this stride and addresses heads
+    densely inside a token, so each token's ``[H, D]`` (or ``[H]``) block must
+    be contiguous, tokens must not overlap, and with ``B > 1`` sequence ``n``
+    must start at token ``n * T`` (dense batch). Column slices of a wider
diff -- vllm/models/glm5next/amd/ops/third_party/kda/kernels.py
@@ -24,7 +24,10 @@
-from .fused_recurrent import fused_recurrent_gated_delta_rule_fwd_kernel
+from .fused_recurrent import (
+    fused_recurrent_gated_delta_rule_fwd_kernel,
+    token_stride,
+)
@@ -70,7 +73,7 @@ def fused_recurrent_kda_fwd(
diff -- tests/models/glm5next/test_kda_recurrent.py
@@ -5,8 +5,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/amd/ops/third_party/kda/fused_recurrent.py` modified +35/-9; `vllm/models/glm5next/amd/ops/third_party/kda/kernels.py` modified +16/-6
  - tests: `tests/models/glm5next/test_kda_recurrent.py` modified +3/-4
- Risk and verification: The diff ships test coverage in `tests/models/glm5next/test_kda_recurrent.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #58008 - [ROCm][Perf][GLM-5.3-Flash] "Fit kpool top-k indices to AITER" with a single Triton kernel

- Link: https://github.com/vllm-project/vllm/pull/58008
- Status/date: merged / 2026-09-30
- Trace source: `git log --name-only -- <model-files>` found it through `tests/v1/attention/test_rocm_glm5next_sparse.py`; associated commits `2df122e65e87`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +109/-12, 165 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/v1/attention/test_rocm_glm5next_sparse.py` modified +44/-0 (44 lines); hunks: -8,6 +8,7; -26,6 +27,26 @@ def _store_sparse_kv_row_offset_kernel(slot_ptr, output_ptr,...; symbols: _store_sparse_kv_row_offset_kernel, _fit_kpool_indices_reference, test_fit_kpool_indices_preserves_tail_and_best_history, touching `_store_sparse_kv_row_offset_kernel, _fit_kpool_indices_reference, test_fit_kpool_indices_preserves_tail_and_best_history`; `vllm/v1/attention/backends/mla/rocm_aiter_mla_sparse.py` modified +65/-12 (77 lines); hunks: -70,6 +70,50 @@ def _use_rocm_sparse_triton(; -79,20 +123,29 @@ def fit_kpool_indices_to_aiter(; symbols: _use_rocm_sparse_triton, _fit_kpool_indices_kernel, fit_kpool_indices_to_aiter, touching `_use_rocm_sparse_triton, _fit_kpool_indices_kernel, fit_kpool_indices_to_aiter`.
- Code diff details:
  - `tests/v1/attention/test_rocm_glm5next_sparse.py` modified +44/-0 (44 lines); hunks: -8,6 +8,7; -26,6 +27,26 @@ def _store_sparse_kv_row_offset_kernel(slot_ptr, output_ptr,...; symbols: _store_sparse_kv_row_offset_kernel, _fit_kpool_indices_reference, test_fit_kpool_indices_preserves_tail_and_best_history
  - `vllm/v1/attention/backends/mla/rocm_aiter_mla_sparse.py` modified +65/-12 (77 lines); hunks: -70,6 +70,50 @@ def _use_rocm_sparse_triton(; -79,20 +123,29 @@ def fit_kpool_indices_to_aiter(; symbols: _use_rocm_sparse_triton, _fit_kpool_indices_kernel, fit_kpool_indices_to_aiter
- Key code excerpts:

```diff
diff -- tests/v1/attention/test_rocm_glm5next_sparse.py
@@ -8,6 +8,7 @@
+from vllm.utils.torch_utils import set_random_seed
@@ -26,6 +27,26 @@ def _store_sparse_kv_row_offset_kernel(slot_ptr, output_ptr, stride: tl.constexp
+def _fit_kpool_indices_reference(
+    token_indices: torch.Tensor, topk_tokens: int
+) -> torch.Tensor:
+    history = token_indices[:, :topk_tokens]
diff -- vllm/v1/attention/backends/mla/rocm_aiter_mla_sparse.py
@@ -70,6 +70,50 @@ def _use_rocm_sparse_triton(
+@triton.jit
+def _fit_kpool_indices_kernel(
+    token_indices_ptr,  # int32 [num_tokens, NUM_TOPK_TOKENS + TAIL_WIDTH]
+    out_ptr,  # int32 [num_tokens, NUM_TOPK_TOKENS]
+    ti_stride0,
+    ti_stride1,
```

- Extracted files (not manually reviewed):
  - tests: `tests/v1/attention/test_rocm_glm5next_sparse.py` modified +44/-0
  - runtime: `vllm/v1/attention/backends/mla/rocm_aiter_mla_sparse.py` modified +65/-12
- Risk and verification: The diff ships test coverage in `tests/v1/attention/test_rocm_glm5next_sparse.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #57387 - [Model] Use upstream GLM-5.3 and Qwen4-Exp configs and processor

- Link: https://github.com/vllm-project/vllm/pull/57387
- Status/date: merged / 2026-10-02
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/glm5next/test_sequence_parallel.py`, `tests/models/multimodal/processing/test_glm5next.py`, `vllm/models/glm5next/common/attention.py`, `vllm/models/glm5next/common/kda.py`, `vllm/models/glm5next/common/model.py` and 7 files; associated commits `e3cae8d2ac6b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 36 files, +365/-2384, 3571 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/transformers_utils/processors/test_glm5next.py` removed +0/-389 (389 lines); hunks: -1,389 +0,0; symbols: resize, test_smart_resize_reference_values, test_smart_resize_stays_snapped_and_positive, test_smart_resize_rejects_degenerate_inputs, touching `resize, test_smart_resize_reference_values, test_smart_resize_stays_snapped_and_positive`; `vllm/models/glm5next/common/multimodal.py` modified +68/-52 (120 lines); hunks: -3,13 +3,14; -44,7 +45,6; symbols: load_weights, Glm5NextProcessingInfo, _glm5_hf_processor, get_hf_processor, touching `load_weights, Glm5NextProcessingInfo, _glm5_hf_processor`; `vllm/models/glm5next/common/model.py` modified +74/-26 (100 lines); hunks: -6,6 +6,7; -83,7 +84,6; symbols: _is_moe, _is_kda_layer, _is_linear_attn, _validate_supported_config, touching `_is_moe, _is_kda_layer, _is_linear_attn`; `tests/models/multimodal/processing/test_glm5next.py` modified +16/-33 (49 lines); hunks: -15,16 +15,15; -48,27 +47,16 @@ def _pixel_path_grid(; symbols: _pixel_path_grid, test_video_placeholders_match_encoder_rows, touching `_pixel_path_grid, test_video_placeholders_match_encoder_rows`.
- Code diff details:
  - `tests/transformers_utils/processors/test_glm5next.py` removed +0/-389 (389 lines); hunks: -1,389 +0,0; symbols: resize, test_smart_resize_reference_values, test_smart_resize_stays_snapped_and_positive, test_smart_resize_rejects_degenerate_inputs
  - `vllm/models/glm5next/common/multimodal.py` modified +68/-52 (120 lines); hunks: -3,13 +3,14; -44,7 +45,6; symbols: load_weights, Glm5NextProcessingInfo, _glm5_hf_processor, get_hf_processor
  - `vllm/models/glm5next/common/model.py` modified +74/-26 (100 lines); hunks: -6,6 +6,7; -83,7 +84,6; symbols: _is_moe, _is_kda_layer, _is_linear_attn, _validate_supported_config
  - `tests/models/multimodal/processing/test_glm5next.py` modified +16/-33 (49 lines); hunks: -15,16 +15,15; -48,27 +47,16 @@ def _pixel_path_grid(; symbols: _pixel_path_grid, test_video_placeholders_match_encoder_rows
  - `vllm/models/qwen4_exp/amd/model.py` modified +10/-37 (47 lines); hunks: -7,6 +7,7; -47,7 +48,6; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- tests/transformers_utils/processors/test_glm5next.py
@@ -1,389 +0,0 @@
-# SPDX-License-Identifier: Apache-2.0
-# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
-"""Unit tests for the vLLM-native GLM-5.3-Flash multimodal processor."""
-import math
-import pytest
-import torch
diff -- vllm/models/glm5next/common/multimodal.py
@@ -3,13 +3,14 @@
-from functools import cached_property, partial
+from functools import partial
+from transformers.video_utils import VideoMetadata
@@ -44,7 +45,6 @@
-from vllm.transformers_utils.processors.glm5next import glm_sample_frame_indices
@@ -616,37 +616,48 @@ def load_weights(self, weights) -> set[str]:
diff -- vllm/models/glm5next/common/model.py
@@ -6,6 +6,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/transformers_utils/processors/test_glm5next.py` removed +0/-389; `tests/models/multimodal/processing/test_glm5next.py` modified +16/-33
  - runtime: `vllm/models/glm5next/common/multimodal.py` modified +68/-52; `vllm/models/glm5next/common/model.py` modified +74/-26; `vllm/models/qwen4_exp/amd/model.py` modified +10/-37; `vllm/models/qwen4_exp/nvidia/model.py` modified +10/-37; `vllm/models/glm5next/common/attention.py` modified +18/-14; `vllm/models/glm5next/common/mtp.py` modified +4/-4
- Risk and verification: The diff ships test coverage in `tests/models/glm5next/test_sequence_parallel.py`, `tests/models/multimodal/processing/test_glm5next.py`, `tests/models/qwen4_exp/test_config.py`, `tests/models/qwen4_exp/test_ple.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #58167 - [ROCm][Perf][GLM-5.3-Flash] Add AITER topk backend for decodes

- Link: https://github.com/vllm-project/vllm/pull/58167
- Status/date: merged / 2026-10-02
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/glm5next/test_sparse_indexer_topk_dispatch.py`, `vllm/models/glm5next/amd/sparse_indexer.py`; associated commits `98b29aa99aee`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +705/-240, 1241 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/glm5next/test_sparse_indexer_topk_dispatch.py` modified +72/-14 (86 lines); hunks: -8,10 +8,6; -20,17 +16,10 @@ def _require_deep_gemm() -> None:; symbols: _require_deep_gemm, test_kpool_indexer_dispatches_through_shared_topk_backend, _build, touching `_require_deep_gemm, test_kpool_indexer_dispatches_through_shared_topk_backend, _build`; `vllm/models/glm5next/amd/sparse_indexer.py` modified +76/-6 (82 lines); hunks: -8,10 +8,11; -24,6 +25,7; symbols: _kpool_compress_insert, _kpool_decode_topk_backend, sparse_attn_indexer_kpool, touching `_kpool_compress_insert, _kpool_decode_topk_backend, sparse_attn_indexer_kpool`.
- Code diff details:
  - `tests/models/glm5next/test_sparse_indexer_topk_dispatch.py` modified +72/-14 (86 lines); hunks: -8,10 +8,6; -20,17 +16,10 @@ def _require_deep_gemm() -> None:; symbols: _require_deep_gemm, test_kpool_indexer_dispatches_through_shared_topk_backend, _build
  - `vllm/models/glm5next/amd/sparse_indexer.py` modified +76/-6 (82 lines); hunks: -8,10 +8,11; -24,6 +25,7; symbols: _kpool_compress_insert, _kpool_decode_topk_backend, sparse_attn_indexer_kpool
- Key code excerpts:

```diff
diff -- tests/models/glm5next/test_sparse_indexer_topk_dispatch.py
@@ -8,10 +8,6 @@
-pytestmark = pytest.mark.skipif(
-    not current_platform.is_cuda(), reason="CUDA-only dispatch"
-)
@@ -20,17 +16,10 @@ def _require_deep_gemm() -> None:
-@pytest.mark.parametrize("backend", ["auto", "persistent", "cooperative", "torch"])
-def test_kpool_indexer_dispatches_through_shared_topk_backend(backend: str) -> None:
diff -- vllm/models/glm5next/amd/sparse_indexer.py
@@ -8,10 +8,11 @@
-from vllm.config import get_current_vllm_config_or_none
+from vllm.config import CUDAGraphMode, get_current_vllm_config_or_none
+from vllm.model_executor.layers.indexer_topk import get_indexer_topk
@@ -24,6 +25,7 @@
+from vllm.utils.math_utils import cdiv
@@ -37,6 +39,9 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/glm5next/test_sparse_indexer_topk_dispatch.py` modified +72/-14
  - runtime: `vllm/models/glm5next/amd/sparse_indexer.py` modified +76/-6
- Risk and verification: The diff ships test coverage in `tests/kernels/test_top_k_per_row.py`, `tests/models/glm5next/test_sparse_indexer_topk_dispatch.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #59126 - [Bugfix][Multimodal] Fix GLM-5.3-Flash vision tower crashes on image input

- Link: https://github.com/vllm-project/vllm/pull/59126
- Status/date: merged / 2026-10-02
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/common/multimodal.py`; associated commits `097989299222`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +4/-3, 35 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/common/multimodal.py` modified +4/-3 (7 lines); hunks: -46,6 +46,7; -395,7 +396,7 @@ def __init__(; symbols: __init__, rot_pos_emb, forward, touching `__init__, rot_pos_emb, forward`.
- Code diff details:
  - `vllm/models/glm5next/common/multimodal.py` modified +4/-3 (7 lines); hunks: -46,6 +46,7; -395,7 +396,7 @@ def __init__(; symbols: __init__, rot_pos_emb, forward
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/common/multimodal.py
@@ -46,6 +46,7 @@
+from vllm.utils.torch_utils import async_tensor_h2d
@@ -395,7 +396,7 @@ def __init__(
-            max_position=8192,
+            max_position=text_config.max_position_embeddings,
@@ -479,7 +480,7 @@ def rot_pos_emb(
-        pos_ids = pos_ids.to(cos.device, non_blocking=True)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/common/multimodal.py` modified +4/-3
- Risk and verification: Runtime changes concentrate in `vllm/models/glm5next/common/multimodal.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #59565 - [Bugfix][GLM-5.3] Size the image encoder cache from the exact token ceiling

- Link: https://github.com/vllm-project/vllm/pull/59565
- Status/date: merged / 2026-10-02
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_glm5next.py`, `vllm/models/glm5next/common/multimodal.py`; associated commits `5688a4dd4a1e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +75/-0, 93 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/processing/test_glm5next.py` modified +51/-0 (51 lines); hunks: -188,3 +188,54 @@ def test_mm_device_do_normalize():; symbols: test_mm_device_do_normalize, _image_info, test_image_encoder_cache_covers_full_token_budget, test_image_encoder_cache_follows_max_pixels_override, touching `test_mm_device_do_normalize, _image_info, test_image_encoder_cache_covers_full_token_budget`; `vllm/models/glm5next/common/multimodal.py` modified +24/-0 (24 lines); hunks: -2,6 +2,7; -672,6 +673,29 @@ def _get_video_max_pixels(self) -> int:; symbols: _get_video_max_pixels, get_image_size_with_most_features, _get_video_second_idx_glm46v, touching `_get_video_max_pixels, get_image_size_with_most_features, _get_video_second_idx_glm46v`.
- Code diff details:
  - `tests/models/multimodal/processing/test_glm5next.py` modified +51/-0 (51 lines); hunks: -188,3 +188,54 @@ def test_mm_device_do_normalize():; symbols: test_mm_device_do_normalize, _image_info, test_image_encoder_cache_covers_full_token_budget, test_image_encoder_cache_follows_max_pixels_override
  - `vllm/models/glm5next/common/multimodal.py` modified +24/-0 (24 lines); hunks: -2,6 +2,7; -672,6 +673,29 @@ def _get_video_max_pixels(self) -> int:; symbols: _get_video_max_pixels, get_image_size_with_most_features, _get_video_second_idx_glm46v
- Key code excerpts:

```diff
diff -- tests/models/multimodal/processing/test_glm5next.py
@@ -188,3 +188,54 @@ def test_mm_device_do_normalize():
+def _image_info(**kwargs):
+    ctx = build_model_context(
+        "zai-org/GLM-5.3-Flash",
+        limit_mm_per_prompt={"image": 1},
+        **kwargs,
+    )
diff -- vllm/models/glm5next/common/multimodal.py
@@ -2,6 +2,7 @@
+import math
@@ -672,6 +673,29 @@ def _get_video_max_pixels(self) -> int:
+    def get_image_size_with_most_features(self) -> ImageSize:
+        # The inherited square probe strands budget whenever the token
+        # ceiling is not a perfect square: with max_image_tokens=8000 the
+        # square refits to 2492x2492 (89x89 = 7921 tokens) while a
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/processing/test_glm5next.py` modified +51/-0
  - runtime: `vllm/models/glm5next/common/multimodal.py` modified +24/-0
- Risk and verification: The diff ships test coverage in `tests/models/multimodal/processing/test_glm5next.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #56974 - [Bugfix][GLM-5.3-Flash] Keep batch x heads out of gridDim.z in the GLM-5.3-Flash fused recurrent KDA kernel

- Link: https://github.com/vllm-project/vllm/pull/56974
- Status/date: merged / 2026-10-05
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/glm5next/test_kda_recurrent.py`, `vllm/models/glm5next/nvidia/ops/third_party/kda/fused_recurrent.py`, `vllm/models/glm5next/nvidia/ops/third_party/kda/kernels.py`; associated commits `ae53b06898bc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +78/-3, 109 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/glm5next/test_kda_recurrent.py` modified +71/-0 (71 lines); hunks: -194,6 +194,77 @@ def test_fused_recurrent_kda_rejects_unaddressable_layouts():; symbols: test_fused_recurrent_kda_rejects_unaddressable_layouts, test_fused_recurrent_kda_more_than_65535_programs, run, touching `test_fused_recurrent_kda_rejects_unaddressable_layouts, test_fused_recurrent_kda_more_than_65535_programs, run`; `vllm/models/glm5next/nvidia/ops/third_party/kda/fused_recurrent.py` modified +4/-2 (6 lines); hunks: -87,7 +87,7 @@ def fused_recurrent_gated_delta_rule_fwd_kernel(; -260,7 +260,9 @@ def fused_recurrent_gated_delta_rule_fwd(; symbols: fused_recurrent_gated_delta_rule_fwd_kernel, fused_recurrent_gated_delta_rule_fwd, touching `fused_recurrent_gated_delta_rule_fwd_kernel, fused_recurrent_gated_delta_rule_fwd`; `vllm/models/glm5next/nvidia/ops/third_party/kda/kernels.py` modified +3/-1 (4 lines); hunks: -95,7 +95,9 @@ def fused_recurrent_kda_fwd(; symbols: fused_recurrent_kda_fwd, touching `fused_recurrent_kda_fwd`.
- Code diff details:
  - `tests/models/glm5next/test_kda_recurrent.py` modified +71/-0 (71 lines); hunks: -194,6 +194,77 @@ def test_fused_recurrent_kda_rejects_unaddressable_layouts():; symbols: test_fused_recurrent_kda_rejects_unaddressable_layouts, test_fused_recurrent_kda_more_than_65535_programs, run
  - `vllm/models/glm5next/nvidia/ops/third_party/kda/fused_recurrent.py` modified +4/-2 (6 lines); hunks: -87,7 +87,7 @@ def fused_recurrent_gated_delta_rule_fwd_kernel(; -260,7 +260,9 @@ def fused_recurrent_gated_delta_rule_fwd(; symbols: fused_recurrent_gated_delta_rule_fwd_kernel, fused_recurrent_gated_delta_rule_fwd
  - `vllm/models/glm5next/nvidia/ops/third_party/kda/kernels.py` modified +3/-1 (4 lines); hunks: -95,7 +95,9 @@ def fused_recurrent_kda_fwd(; symbols: fused_recurrent_kda_fwd
- Key code excerpts:

```diff
diff -- tests/models/glm5next/test_kda_recurrent.py
@@ -194,6 +194,77 @@ def test_fused_recurrent_kda_rejects_unaddressable_layouts():
+@pytest.mark.skipif(
+    not current_platform.is_cuda(), reason="The large-grid fix is NVIDIA-only"
+)
+@pytest.mark.parametrize("num_seqs,num_heads", [(1024, 64), (2048, 48)])
+def test_fused_recurrent_kda_more_than_65535_programs(num_seqs: int, num_heads: int):
+    """Regression test for the launch grid.
diff -- vllm/models/glm5next/nvidia/ops/third_party/kda/fused_recurrent.py
@@ -87,7 +87,7 @@ def fused_recurrent_gated_delta_rule_fwd_kernel(
-    i_k, i_v, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
+    i_nh, i_v, i_k = tl.program_id(0), tl.program_id(1), tl.program_id(2)
@@ -260,7 +260,9 @@ def fused_recurrent_gated_delta_rule_fwd(
-    grid = (NK, NV, N * HV)
+    # N * HV goes in gridDim.x: gridDim.z is capped at 65535 and batch x heads exceeds it
+    # (e.g. GLM-5.3-Flash at TP=1: 1024 x 64 = 65536 -> "invalid argument" at CUDA-graph capture).
diff -- vllm/models/glm5next/nvidia/ops/third_party/kda/kernels.py
@@ -95,7 +95,9 @@ def fused_recurrent_kda_fwd(
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/glm5next/test_kda_recurrent.py` modified +71/-0
  - runtime: `vllm/models/glm5next/nvidia/ops/third_party/kda/fused_recurrent.py` modified +4/-2; `vllm/models/glm5next/nvidia/ops/third_party/kda/kernels.py` modified +3/-1
- Risk and verification: The selected diff files include tests in `tests/models/glm5next/test_kda_recurrent.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #59211 - [Model][GLM-5.3-Flash] Support DCP for the kpool sparse indexer

- Link: https://github.com/vllm-project/vllm/pull/59211
- Status/date: merged / 2026-10-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/amd/sparse_indexer.py`, `vllm/models/glm5next/common/attention.py`, `vllm/models/glm5next/nvidia/sparse_indexer.py`; associated commits `30d4032363d4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +242/-37, 537 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/nvidia/sparse_indexer.py` modified +86/-27 (113 lines); hunks: -7,10 +7,12; -121,6 +123,9 @@ def sparse_attn_indexer_kpool(; symbols: sparse_attn_indexer_kpool, touching `sparse_attn_indexer_kpool`; `vllm/models/glm5next/amd/sparse_indexer.py` modified +4/-0 (4 lines); hunks: -733,6 +733,10 @@ def __init__(; symbols: __init__, forward_hip, touching `__init__, forward_hip`; `vllm/models/glm5next/common/attention.py` modified +3/-0 (3 lines); hunks: -209,6 +209,9 @@ def get_kv_cache_spec(self, vllm_config: VllmConfig):; symbols: get_kv_cache_spec, get_attn_backend, touching `get_kv_cache_spec, get_attn_backend`.
- Code diff details:
  - `vllm/models/glm5next/nvidia/sparse_indexer.py` modified +86/-27 (113 lines); hunks: -7,10 +7,12; -121,6 +123,9 @@ def sparse_attn_indexer_kpool(; symbols: sparse_attn_indexer_kpool
  - `vllm/models/glm5next/amd/sparse_indexer.py` modified +4/-0 (4 lines); hunks: -733,6 +733,10 @@ def __init__(; symbols: __init__, forward_hip
  - `vllm/models/glm5next/common/attention.py` modified +3/-0 (3 lines); hunks: -209,6 +209,9 @@ def get_kv_cache_spec(self, vllm_config: VllmConfig):; symbols: get_kv_cache_spec, get_attn_backend
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/nvidia/sparse_indexer.py
@@ -7,10 +7,12 @@
+from vllm.distributed import get_dcp_group
+from vllm.model_executor.layers.sparse_attn_indexer import _merge_dcp_topk_global
@@ -121,6 +123,9 @@ def sparse_attn_indexer_kpool(
+    dcp_rank: int = 0,
+    dcp_world_size: int = 1,
+    cp_kv_cache_interleave_size: int = 1,
diff -- vllm/models/glm5next/amd/sparse_indexer.py
@@ -733,6 +733,10 @@ def __init__(
+        if cfg is not None and cfg.parallel_config.decode_context_parallel_size > 1:
+            raise NotImplementedError(
+                "SparseAttnIndexerKpool on ROCm does not support DCP."
+            )
diff -- vllm/models/glm5next/common/attention.py
@@ -209,6 +209,9 @@ def get_kv_cache_spec(self, vllm_config: VllmConfig):
+            # Tiny per-request ring; every DCP rank keeps the full tail so the
+            # rank owning a pool can compress it.
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/nvidia/sparse_indexer.py` modified +86/-27; `vllm/models/glm5next/amd/sparse_indexer.py` modified +4/-0; `vllm/models/glm5next/common/attention.py` modified +3/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/glm5next/nvidia/sparse_indexer.py`, `vllm/models/glm5next/amd/sparse_indexer.py`, `vllm/models/glm5next/common/attention.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #59221 - [ROCm][Perf][GLM-5.3-Flash] Enable AITER fused shared experts on gfx950

- Link: https://github.com/vllm-project/vllm/pull/59221
- Status/date: merged / 2026-10-07
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/common/model.py`, `vllm/models/glm5next/common/mtp.py`; associated commits `2a54f6b625f2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +213/-6, 362 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/common/model.py` modified +82/-3 (85 lines); hunks: -23,6 +23,10; -258,7 +262,12 @@ def __init__(; symbols: __init__, get_layer, load_weights, touching `__init__, get_layer, load_weights`; `vllm/models/glm5next/common/mtp.py` modified +14/-1 (15 lines); hunks: -10,6 +10,9; -30,6 +33,8; symbols: __init__, set_moe_parameters, load_weights, touching `__init__, set_moe_parameters, load_weights`.
- Code diff details:
  - `vllm/models/glm5next/common/model.py` modified +82/-3 (85 lines); hunks: -23,6 +23,10; -258,7 +262,12 @@ def __init__(; symbols: __init__, get_layer, load_weights
  - `vllm/models/glm5next/common/mtp.py` modified +14/-1 (15 lines); hunks: -10,6 +10,9; -30,6 +33,8; symbols: __init__, set_moe_parameters, load_weights
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/common/model.py
@@ -23,6 +23,10 @@
+from vllm.model_executor.layers.fused_moe.utils import (
+    is_model_fused_shared_expert_compatible,
+    resolve_layer_fused_shared_expert,
+)
@@ -258,7 +262,12 @@ def __init__(
-        if config.n_shared_experts is None:
diff -- vllm/models/glm5next/common/mtp.py
@@ -10,6 +10,9 @@
+from vllm.model_executor.layers.fused_moe.utils import (
+    is_model_fused_shared_expert_compatible,
+)
@@ -30,6 +33,8 @@
+    _fused_shared_expert_name,
+    _num_fused_shared_experts,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/common/model.py` modified +82/-3; `vllm/models/glm5next/common/mtp.py` modified +14/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/glm5next/common/model.py`, `vllm/models/glm5next/common/mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #60032 - [Model][GLM-5.3-Flash] Warm up the DCP top-k merge kernels for the kpool indexer

- Link: https://github.com/vllm-project/vllm/pull/60032
- Status/date: merged / 2026-10-08
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/nvidia/sparse_indexer.py`; associated commits `70bdce6133d0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +9/-0, 23 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/nvidia/sparse_indexer.py` modified +9/-0 (9 lines); hunks: -26,6 +26,7; -717,6 +718,14 @@ def __init__(; symbols: __init__, cp_kv_cache_interleave_size, touching `__init__, cp_kv_cache_interleave_size`.
- Code diff details:
  - `vllm/models/glm5next/nvidia/sparse_indexer.py` modified +9/-0 (9 lines); hunks: -26,6 +26,7; -717,6 +718,14 @@ def __init__(; symbols: __init__, cp_kv_cache_interleave_size
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/nvidia/sparse_indexer.py
@@ -26,6 +26,7 @@
+from vllm.utils.import_utils import has_cutedsl
@@ -717,6 +718,14 @@ def __init__(
+            if current_platform.is_cuda() and has_cutedsl():
+                from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (  # noqa: E501
+                    _PACK_DCP_TOPK_CANDIDATES_KERNEL,
+                    _STABLE_TOPK_FROM_GATHERED_CANDIDATES_KERNEL,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/nvidia/sparse_indexer.py` modified +9/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/glm5next/nvidia/sparse_indexer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #56983 - [Spec Decode][Model] Support DFlash2 draft models with GLM-5.3-Flash

- Link: https://github.com/vllm-project/vllm/pull/56983
- Status/date: merged / 2026-10-08
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/common/model.py`; associated commits `2274e86842d6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +47/-4, 114 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/common/model.py` modified +47/-4 (51 lines); hunks: -66,9 +66,11; -684,7 +686,7 @@ def hc_fused_post_pre(; symbols: hc_fused_post_pre, Glm5NextModel, __init__, get_layer, touching `hc_fused_post_pre, Glm5NextModel, __init__`.
- Code diff details:
  - `vllm/models/glm5next/common/model.py` modified +47/-4 (51 lines); hunks: -66,9 +66,11; -684,7 +686,7 @@ def hc_fused_post_pre(; symbols: hc_fused_post_pre, Glm5NextModel, __init__, get_layer
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/common/model.py
@@ -66,9 +66,11 @@
+    EagleModelMixin,
+    SupportsEagle3,
@@ -684,7 +686,7 @@ def hc_fused_post_pre(
-class Glm5NextModel(nn.Module):
+class Glm5NextModel(nn.Module, EagleModelMixin):
@@ -742,6 +744,7 @@ def get_layer(prefix: str):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/common/model.py` modified +47/-4
- Risk and verification: Runtime changes concentrate in `vllm/models/glm5next/common/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #60763 - [Bugfix][Spec Decode] Fix GLM-5.3-Flash DFlash2/EAGLE3 aux hidden-state capture with the upstream config

- Link: https://github.com/vllm-project/vllm/pull/60763
- Status/date: merged / 2026-10-09
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/common/model.py`; associated commits `d095e61c0b38`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-1, 9 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/common/model.py` modified +1/-1 (2 lines); hunks: -788,7 +788,7 @@ def _aux_hidden_state(; symbols: _aux_hidden_state, forward, touching `_aux_hidden_state, forward`.
- Code diff details:
  - `vllm/models/glm5next/common/model.py` modified +1/-1 (2 lines); hunks: -788,7 +788,7 @@ def _aux_hidden_state(; symbols: _aux_hidden_state, forward
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/common/model.py
@@ -788,7 +788,7 @@ def _aux_hidden_state(
-        return hc_contract(completed, self.config.mhc_num_residual_streams)
+        return hc_contract(completed, self.config.hc_mult)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/common/model.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/glm5next/common/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #57169 - [KV Cache] GLM-5.3-Flash: use the generic packed KV layout; CircularBufferSpec tail with speculative ring slots

- Link: https://github.com/vllm-project/vllm/pull/57169
- Status/date: merged / 2026-10-09
- Trace source: `git log --name-only -- <model-files>` found it through `tests/v1/attention/test_glm5next_indexer_block_sizes.py`, `tests/v1/attention/test_rocm_glm5next_sparse.py`, `vllm/models/glm5next/common/attention.py`, `vllm/models/glm5next/nvidia/ops/kpool_compress.py`; associated commits `02e55d2af38a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 83 files, +1281/-1987, 6039 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/common/attention.py` modified +14/-50 (64 lines); hunks: -33,9 +33,9; -89,15 +89,9 @@ class Glm5NextIndexerCache(DeepseekV32IndexerCache):; symbols: Glm5NextIndexerCache, __init__, get_kv_cache_spec, touching `Glm5NextIndexerCache, __init__, get_kv_cache_spec`; `vllm/model_executor/layers/attention/mla_attention.py` modified +0/-8 (8 lines); hunks: -1376,14 +1376,6 @@ def get_kv_cache_spec(self, vllm_config: VllmConfig) -> K...; symbols: get_kv_cache_spec, _v_up_proj, touching `get_kv_cache_spec, _v_up_proj`; `vllm/models/glm5next/nvidia/ops/kpool_compress.py` modified +0/-5 (5 lines); hunks: -396,11 +396,6 @@ def _kpool_tail_seed_kernel(; symbols: _kpool_tail_seed_kernel, touching `_kpool_tail_seed_kernel`; `tests/kernels/attention/test_deepgemm_attention.py` modified +46/-0 (46 lines); hunks: -313,3 +313,49 @@ def test_deepgemm_fp8_fp4_paged_mqa_logits(batch_size: int,...; symbols: test_deepgemm_fp8_fp4_paged_mqa_logits, test_deepgemm_paged_mqa_packed_manager_block_stride, touching `test_deepgemm_fp8_fp4_paged_mqa_logits, test_deepgemm_paged_mqa_packed_manager_block_stride`.
- Code diff details:
  - `vllm/models/glm5next/common/attention.py` modified +14/-50 (64 lines); hunks: -33,9 +33,9; -89,15 +89,9 @@ class Glm5NextIndexerCache(DeepseekV32IndexerCache):; symbols: Glm5NextIndexerCache, __init__, get_kv_cache_spec
  - `vllm/model_executor/layers/attention/mla_attention.py` modified +0/-8 (8 lines); hunks: -1376,14 +1376,6 @@ def get_kv_cache_spec(self, vllm_config: VllmConfig) -> K...; symbols: get_kv_cache_spec, _v_up_proj
  - `vllm/models/glm5next/nvidia/ops/kpool_compress.py` modified +0/-5 (5 lines); hunks: -396,11 +396,6 @@ def _kpool_tail_seed_kernel(; symbols: _kpool_tail_seed_kernel
  - `tests/kernels/attention/test_deepgemm_attention.py` modified +46/-0 (46 lines); hunks: -313,3 +313,49 @@ def test_deepgemm_fp8_fp4_paged_mqa_logits(batch_size: int,...; symbols: test_deepgemm_fp8_fp4_paged_mqa_logits, test_deepgemm_paged_mqa_packed_manager_block_stride
  - `tests/v1/attention/test_glm5next_indexer_block_sizes.py` added +40/-0 (40 lines); hunks: -0,0 +1,40; symbols: test_glm5next_indexer_kernel_block_sizes
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/common/attention.py
@@ -33,9 +33,9 @@
-from vllm.utils.deep_gemm import PAGED_MQA_PAGE_SIZES
-from vllm.v1.kv_cache_interface import KpoolTailSpec, MLAAttentionSpec
+from vllm.v1.attention.backends.mla.indexer import Glm5NextIndexerBackend
+from vllm.v1.kv_cache_interface import CircularBufferSpec, MLAAttentionSpec
@@ -89,15 +89,9 @@ class Glm5NextIndexerCache(DeepseekV32IndexerCache):
-    ``cache_config.block_size``. DeepGEMM's paged-MQA kernel
diff -- vllm/model_executor/layers/attention/mla_attention.py
@@ -1376,14 +1376,6 @@ def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
-        # SM100 FlashMLA paged kernels also express TMA coordinates in token rows.
-        uses_tma_rows = (
-            self.attn_backend.get_name() == "FLASHMLA_SPARSE"
-            and self.kv_cache_dtype in ("fp8_ds_mla", "nvfp4_ds_mla")
-            and current_platform.is_device_capability_family(100)
-        )
diff -- vllm/models/glm5next/nvidia/ops/kpool_compress.py
@@ -396,11 +396,6 @@ def _kpool_tail_seed_kernel(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/common/attention.py` modified +14/-50; `vllm/model_executor/layers/attention/mla_attention.py` modified +0/-8; `vllm/models/glm5next/nvidia/ops/kpool_compress.py` modified +0/-5
  - tests: `tests/kernels/attention/test_deepgemm_attention.py` modified +46/-0; `tests/v1/attention/test_glm5next_indexer_block_sizes.py` added +40/-0; `tests/v1/attention/test_rocm_glm5next_sparse.py` modified +6/-0
- Risk and verification: The selected diff files include tests in `tests/kernels/attention/test_deepgemm_attention.py`, `tests/v1/attention/test_glm5next_indexer_block_sizes.py`, `tests/v1/attention/test_rocm_glm5next_sparse.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #54951 - [Perf][GLM-5.3-Flash] Shard long-context indexer prefill rows across TP

- Link: https://github.com/vllm-project/vllm/pull/54951
- Status/date: merged / 2026-10-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/nvidia/sparse_indexer.py`; associated commits `3e8e1364ff41`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +436/-38, 658 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/nvidia/sparse_indexer.py` modified +40/-23 (63 lines); hunks: -12,7 +12,11; -169,6 +173,10 @@ def sparse_attn_indexer_kpool(; symbols: sparse_attn_indexer_kpool, touching `sparse_attn_indexer_kpool`.
- Code diff details:
  - `vllm/models/glm5next/nvidia/sparse_indexer.py` modified +40/-23 (63 lines); hunks: -12,7 +12,11; -169,6 +173,10 @@ def sparse_attn_indexer_kpool(; symbols: sparse_attn_indexer_kpool
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/nvidia/sparse_indexer.py
@@ -12,7 +12,11 @@
-from vllm.model_executor.layers.sparse_attn_indexer import _merge_dcp_topk_global
+from vllm.model_executor.layers.sparse_attn_indexer import (
+    PrefillRowShard,
+    _merge_dcp_topk_global,
+    _reserve_row_shard_exchange_transient,
+)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/nvidia/sparse_indexer.py` modified +40/-23
- Risk and verification: Runtime changes concentrate in `vllm/models/glm5next/nvidia/sparse_indexer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #59147 - [Bugfix][GLM-5.3-Flash] Honor `--mamba-ssm-cache-dtype` for the KDA recurrent state

- Link: https://github.com/vllm-project/vllm/pull/59147
- Status/date: merged / 2026-10-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/glm5next/test_kda_state_dtype.py`, `vllm/models/glm5next/common/kda.py`, `vllm/models/glm5next/common/model.py`; associated commits `f26d9f432ced`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +47/-2, 64 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/glm5next/test_kda_state_dtype.py` added +41/-0 (41 lines); hunks: -0,0 +1,41; symbols: test_kda_recurrent_state_dtype_follows_ssm_cache_dtype, touching `test_kda_recurrent_state_dtype_follows_ssm_cache_dtype`; `vllm/models/glm5next/common/kda.py` modified +3/-1 (4 lines); hunks: -181,7 +181,9 @@ def get_state_dtype(; symbols: get_state_dtype, get_state_shape, touching `get_state_dtype, get_state_shape`; `vllm/models/glm5next/common/model.py` modified +3/-1 (4 lines); hunks: -1092,7 +1092,9 @@ def get_mamba_state_dtype_from_config(; symbols: get_mamba_state_dtype_from_config, touching `get_mamba_state_dtype_from_config`.
- Code diff details:
  - `tests/models/glm5next/test_kda_state_dtype.py` added +41/-0 (41 lines); hunks: -0,0 +1,41; symbols: test_kda_recurrent_state_dtype_follows_ssm_cache_dtype
  - `vllm/models/glm5next/common/kda.py` modified +3/-1 (4 lines); hunks: -181,7 +181,9 @@ def get_state_dtype(; symbols: get_state_dtype, get_state_shape
  - `vllm/models/glm5next/common/model.py` modified +3/-1 (4 lines); hunks: -1092,7 +1092,9 @@ def get_mamba_state_dtype_from_config(; symbols: get_mamba_state_dtype_from_config
- Key code excerpts:

```diff
diff -- tests/models/glm5next/test_kda_state_dtype.py
@@ -0,0 +1,41 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""``--mamba-ssm-cache-dtype`` must reach GLM-5.3-Flash's KDA recurrent state
+(it used to be dropped, leaving the state float32 unconditionally)."""
+from types import SimpleNamespace
+import pytest
diff -- vllm/models/glm5next/common/kda.py
@@ -181,7 +181,9 @@ def get_state_dtype(
-            self.model_config.dtype, self.cache_config.mamba_cache_dtype
+            self.model_config.dtype,
+            self.cache_config.mamba_cache_dtype,
+            self.cache_config.mamba_ssm_cache_dtype,
diff -- vllm/models/glm5next/common/model.py
@@ -1092,7 +1092,9 @@ def get_mamba_state_dtype_from_config(
-            vllm_config.model_config.dtype, vllm_config.cache_config.mamba_cache_dtype
+            vllm_config.model_config.dtype,
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/glm5next/test_kda_state_dtype.py` added +41/-0
  - runtime: `vllm/models/glm5next/common/kda.py` modified +3/-1; `vllm/models/glm5next/common/model.py` modified +3/-1
- Risk and verification: The selected diff files include tests in `tests/models/glm5next/test_kda_state_dtype.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #60753 - [Perf][ROCm][GLM-5.3-Flash] AITER prefill indexer topk

- Link: https://github.com/vllm-project/vllm/pull/60753
- Status/date: merged / 2026-10-14
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/amd/sparse_indexer.py`; associated commits `3f729dafcc5a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +146/-10, 164 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/amd/sparse_indexer.py` modified +27/-10 (37 lines); hunks: -396,16 +396,33 @@ def sparse_attn_indexer_kpool(; symbols: sparse_attn_indexer_kpool, touching `sparse_attn_indexer_kpool`.
- Code diff details:
  - `vllm/models/glm5next/amd/sparse_indexer.py` modified +27/-10 (37 lines); hunks: -396,16 +396,33 @@ def sparse_attn_indexer_kpool(; symbols: sparse_attn_indexer_kpool
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/amd/sparse_indexer.py
@@ -396,16 +396,33 @@ def sparse_attn_indexer_kpool(
-            torch.ops._C.top_k_per_row_prefill(
-                logits,
-                chunk.cu_seqlen_ks,
-                chunk.cu_seqlen_ke,
-                topk_dst,
-                num_rows,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/amd/sparse_indexer.py` modified +27/-10
- Risk and verification: Runtime changes concentrate in `vllm/models/glm5next/amd/sparse_indexer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #62843 - [Perf][GLM-5.3] Enable GLM low-latency BF16 GEMM on SM107

- Link: https://github.com/vllm-project/vllm/pull/62843
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py`; associated commits `38955340b752`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +239/-55, 430 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py` modified +142/-8 (150 lines); hunks: -1,6 +1,13; -64,7 +71,7 @@ def build_plan(self) -> dict[int, ResolvedCall]:; symbols: build_plan, _is_sm103, _low_latency_table, _is_supported_row_major, touching `build_plan, _is_sm103, _low_latency_table`.
- Code diff details:
  - `vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py` modified +142/-8 (150 lines); hunks: -1,6 +1,13; -64,7 +71,7 @@ def build_plan(self) -> dict[int, ResolvedCall]:; symbols: build_plan, _is_sm103, _low_latency_table, _is_supported_row_major
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py
@@ -1,6 +1,13 @@
-"""GLM-5.2 decode GEMM selection for unquantized BF16 on SM103."""
+"""GLM-5.2 decode GEMM selection for unquantized BF16 on SM103/SM107.
+Dispatch is by local ``(N, K)`` weight shape and token count ``M``.
+:data:`GLM52_PROJECTIONS` was measured on B300 (SM103) and
+:data:`GLM52_PROJECTIONS_SM107` on VRNVL72 (SM107). The SM107 table also covers
+the TP4 projections (q_b, o_proj, shared expert) and the replicated indexer
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py` modified +142/-8
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #60991 - [Bugfix] Fuse GLM-5.3 KDA q|k|v convs into one conv1d parameter

- Link: https://github.com/vllm-project/vllm/pull/60991
- Status/date: merged / 2026-10-27
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/glm5next/test_kda_conv_weight_refit.py`, `tests/models/glm5next/test_kda_recurrent.py`, `vllm/models/glm5next/common/kda.py`, `vllm/models/glm5next/common/model.py`; associated commits `de096755ad7b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +184/-46, 274 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/glm5next/test_kda_conv_weight_refit.py` added +133/-0 (133 lines); hunks: -0,0 +1,133; symbols: _checkpoint_weights, _load, _kernel_view, conv1d, touching `_checkpoint_weights, _load, _kernel_view`; `vllm/models/glm5next/common/kda.py` modified +44/-44 (88 lines); hunks: -21,6 +21,9; -160,6 +163,36 @@ def _resolve_kda_prefill_backend(; symbols: _resolve_kda_prefill_backend, _fused_qkv_conv1d, Glm5NextLinearAttention, __init__, touching `_resolve_kda_prefill_backend, _fused_qkv_conv1d, Glm5NextLinearAttention`; `tests/models/glm5next/test_kda_recurrent.py` modified +3/-2 (5 lines); hunks: -303,8 +303,9 @@ def test_prefill_checkpoint_resumes_suffix(monkeypatch, dim_...; symbols: test_prefill_checkpoint_resumes_suffix, touching `test_prefill_checkpoint_resumes_suffix`; `vllm/models/glm5next/common/model.py` modified +4/-0 (4 lines); hunks: -874,6 +874,10 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights, touching `load_weights`.
- Code diff details:
  - `tests/models/glm5next/test_kda_conv_weight_refit.py` added +133/-0 (133 lines); hunks: -0,0 +1,133; symbols: _checkpoint_weights, _load, _kernel_view, conv1d
  - `vllm/models/glm5next/common/kda.py` modified +44/-44 (88 lines); hunks: -21,6 +21,9; -160,6 +163,36 @@ def _resolve_kda_prefill_backend(; symbols: _resolve_kda_prefill_backend, _fused_qkv_conv1d, Glm5NextLinearAttention, __init__
  - `tests/models/glm5next/test_kda_recurrent.py` modified +3/-2 (5 lines); hunks: -303,8 +303,9 @@ def test_prefill_checkpoint_resumes_suffix(monkeypatch, dim_...; symbols: test_prefill_checkpoint_resumes_suffix
  - `vllm/models/glm5next/common/model.py` modified +4/-0 (4 lines); hunks: -874,6 +874,10 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights
- Key code excerpts:

```diff
diff -- tests/models/glm5next/test_kda_conv_weight_refit.py
@@ -0,0 +1,133 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""GLM-5.3-Flash KDA q|k|v short convs are one fused parameter.
+The conv kernels read ``conv1d.weight`` directly, so an RL refit must reach it
+through every write path (#55087), and FULL cudagraphs capture its address, so
+it must never move.
diff -- vllm/models/glm5next/common/kda.py
@@ -21,6 +21,9 @@
+from vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn import (
+    _make_fused_conv1d_weight_loader,
+)
@@ -160,6 +163,36 @@ def _resolve_kda_prefill_backend(
+def _fused_qkv_conv1d(
+    conv_size: int, projection_size: int, tp_size: int, tp_rank: int, prefix: str
diff -- tests/models/glm5next/test_kda_recurrent.py
@@ -303,8 +303,9 @@ def test_prefill_checkpoint_resumes_suffix(monkeypatch, dim_first, num_spec, off
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/glm5next/test_kda_conv_weight_refit.py` added +133/-0; `tests/models/glm5next/test_kda_recurrent.py` modified +3/-2
  - runtime: `vllm/models/glm5next/common/kda.py` modified +44/-44; `vllm/models/glm5next/common/model.py` modified +4/-0
- Risk and verification: The selected diff files include tests in `tests/models/glm5next/test_kda_conv_weight_refit.py`, `tests/models/glm5next/test_kda_recurrent.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #64481 - [Perf][GLM-5.3] Enable GLM low-latency BF16 GEMM on SM100

- Link: https://github.com/vllm-project/vllm/pull/64481
- Status/date: merged / 2026-10-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py`; associated commits `1ca0dfb97612`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +129/-5, 176 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py` modified +126/-3 (129 lines); hunks: -1,10 +1,11; -208,12 +209,134 @@ def build_plan(self) -> dict[int, ResolvedCall]:; symbols: build_plan, _low_latency_table, touching `build_plan, _low_latency_table`.
- Code diff details:
  - `vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py` modified +126/-3 (129 lines); hunks: -1,10 +1,11; -208,12 +209,134 @@ def build_plan(self) -> dict[int, ResolvedCall]:; symbols: build_plan, _low_latency_table
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py
@@ -1,10 +1,11 @@
-"""GLM-5.2 decode GEMM selection for unquantized BF16 on SM103/SM107.
+"""GLM-5.2 decode GEMM selection for unquantized BF16 on SM100/SM103/SM107.
-:data:`GLM52_PROJECTIONS` was measured on B300 (SM103) and
-:data:`GLM52_PROJECTIONS_SM107` on VRNVL72 (SM107). The SM107 table also covers
+:data:`GLM52_PROJECTIONS` was measured on B300 (SM103),
+:data:`GLM52_PROJECTIONS_SM107` on VRNVL72 (SM107) and
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py` modified +126/-3
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #60229 - [Spec Decode][GLM-5.3-Flash] Support adaptive verification

- Link: https://github.com/vllm-project/vllm/pull/60229
- Status/date: merged / 2026-10-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/common/sparse_indexer.py`; associated commits `cebe1097232e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +287/-16, 495 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/common/sparse_indexer.py` modified +29/-10 (39 lines); hunks: -16,29 +16,45 @@ def _build_decode_scatter_indices(; -59,14 +75,17 @@ def _scatter_decode_tokens_by_request(; symbols: _build_decode_scatter_indices, _scatter_decode_tokens_by_request, _decode_topk_seq_lens, touching `_build_decode_scatter_indices, _scatter_decode_tokens_by_request, _decode_topk_seq_lens`.
- Code diff details:
  - `vllm/models/glm5next/common/sparse_indexer.py` modified +29/-10 (39 lines); hunks: -16,29 +16,45 @@ def _build_decode_scatter_indices(; -59,14 +75,17 @@ def _scatter_decode_tokens_by_request(; symbols: _build_decode_scatter_indices, _scatter_decode_tokens_by_request, _decode_topk_seq_lens
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/common/sparse_indexer.py
@@ -16,29 +16,45 @@ def _build_decode_scatter_indices(
-    batch, with ``n == decode_lens.sum()`` as a host int (avoids a
-    device sync and keeps both repeat_interleaves sync-free).
+    batch. ``n`` is the graph-padded token count and may be larger than
+    ``decode_lens.sum()`` under adaptive verification. All graph-padding tokens
+    are mapped to a dummy request that is appended as the last one
+    (``idx=num_requests``).
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/common/sparse_indexer.py` modified +29/-10
- Risk and verification: Runtime changes concentrate in `vllm/models/glm5next/common/sparse_indexer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #64071 - [EPD] Metadata-only image and video inputs for GLM-5.3-Flash

- Link: https://github.com/vllm-project/vllm/pull/64071
- Status/date: merged / 2026-10-30
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/glm5next/test_epd_metadata.py`, `tests/models/multimodal/processing/test_glm5next.py`, `vllm/models/glm5next/common/multimodal.py`; associated commits `a17e79abde45`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +636/-52, 834 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/processing/test_glm5next.py` modified +214/-1 (215 lines); hunks: -9,9 +9,14; -21,13 +26,179; symbols: _video_with_metadata, test_glm5_metadata_only_roundtrip, test_glm5_raw_video_timestamps_follow_sampled_frames, processor, touching `_video_with_metadata, test_glm5_metadata_only_roundtrip, test_glm5_raw_video_timestamps_follow_sampled_frames`; `tests/models/glm5next/test_epd_metadata.py` added +132/-0 (132 lines); hunks: -0,0 +1,132; symbols: test_glm5_image_metadata_requires_ec_consumer, test_glm5_video_metadata_requires_timestamps, test_glm_dict_embeds_must_match_grid_and_hidden_size, touching `test_glm5_image_metadata_requires_ec_consumer, test_glm5_video_metadata_requires_timestamps, test_glm_dict_embeds_must_match_grid_and_hidden_size`; `vllm/models/glm5next/common/multimodal.py` modified +8/-9 (17 lines); hunks: -713,13 +713,15 @@ def _get_video_second_idx_glm46v(; -820,10 +822,7 @@ def _get_vision_info(; symbols: _get_video_second_idx_glm46v, _get_vision_info, Glm5NextMultiModalProcessor, _hf_processor_applies_updates, touching `_get_video_second_idx_glm46v, _get_vision_info, Glm5NextMultiModalProcessor`.
- Code diff details:
  - `tests/models/multimodal/processing/test_glm5next.py` modified +214/-1 (215 lines); hunks: -9,9 +9,14; -21,13 +26,179; symbols: _video_with_metadata, test_glm5_metadata_only_roundtrip, test_glm5_raw_video_timestamps_follow_sampled_frames, processor
  - `tests/models/glm5next/test_epd_metadata.py` added +132/-0 (132 lines); hunks: -0,0 +1,132; symbols: test_glm5_image_metadata_requires_ec_consumer, test_glm5_video_metadata_requires_timestamps, test_glm_dict_embeds_must_match_grid_and_hidden_size
  - `vllm/models/glm5next/common/multimodal.py` modified +8/-9 (17 lines); hunks: -713,13 +713,15 @@ def _get_video_second_idx_glm46v(; -820,10 +822,7 @@ def _get_vision_info(; symbols: _get_video_second_idx_glm46v, _get_vision_info, Glm5NextMultiModalProcessor, _hf_processor_applies_updates
- Key code excerpts:

```diff
diff -- tests/models/multimodal/processing/test_glm5next.py
@@ -9,9 +9,14 @@
-The checks below are arithmetic: no weights, no GPU.
+The grid checks below are arithmetic: no weights, no GPU.
+``test_glm5_metadata_only_roundtrip`` loads the processor and compares
+raw media with metadata-only prompts.
+import json
+import numpy as np
diff -- tests/models/glm5next/test_epd_metadata.py
@@ -0,0 +1,132 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""EPD metadata-only parser contract shared by GLM-4V and GLM-5.3-Flash."""
+import pytest
+import torch
+from vllm.model_executor.models.glm4_1v import Glm4vMultiModalDataParser
diff -- vllm/models/glm5next/common/multimodal.py
@@ -713,13 +713,15 @@ def _get_video_second_idx_glm46v(
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/processing/test_glm5next.py` modified +214/-1; `tests/models/glm5next/test_epd_metadata.py` added +132/-0
  - runtime: `vllm/models/glm5next/common/multimodal.py` modified +8/-9
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/processing/test_glm5next.py`, `tests/models/glm5next/test_epd_metadata.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #64644 - [CI] Fix mypy errors in test_glm5next.py

- Link: https://github.com/vllm-project/vllm/pull/64644
- Status/date: merged / 2026-10-30
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_glm5next.py`; associated commits `335dd77b0916`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +7/-5, 22 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/processing/test_glm5next.py` modified +7/-5 (12 lines); hunks: -158,14 +158,16 @@ def test_glm5_raw_video_timestamps_follow_sampled_frames():; symbols: test_glm5_raw_video_timestamps_follow_sampled_frames, touching `test_glm5_raw_video_timestamps_follow_sampled_frames`.
- Code diff details:
  - `tests/models/multimodal/processing/test_glm5next.py` modified +7/-5 (12 lines); hunks: -158,14 +158,16 @@ def test_glm5_raw_video_timestamps_follow_sampled_frames():; symbols: test_glm5_raw_video_timestamps_follow_sampled_frames
- Key code excerpts:

```diff
diff -- tests/models/multimodal/processing/test_glm5next.py
@@ -158,14 +158,16 @@ def test_glm5_raw_video_timestamps_follow_sampled_frames():
-    item = raw["mm_kwargs"]["video"][0].get_data()
+    video_item = raw["mm_kwargs"]["video"][0]
+    assert video_item is not None
+    item = video_item.get_data()
-    grid_t = int(grid.reshape(-1)[0] if hasattr(grid, "reshape") else grid[0])
-    if hasattr(timestamps, "reshape"):
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/processing/test_glm5next.py` modified +7/-5
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/processing/test_glm5next.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #62424 - [Rust Frontend] Add native GLM-5.3 / GLM-5.3-Flash chat rendering

- Link: https://github.com/vllm-project/vllm/pull/62424
- Status/date: merged / 2026-10-30
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/zai-org/GLM-5.3-Flash.yaml`, `recipes/models/zai-org/GLM-5.3.yaml`, `rust/src/chat/src/renderer/glm5_next/encoding.rs`, `rust/src/chat/src/renderer/glm5_next/fixtures/glm_5_3.jinja`, `rust/src/chat/src/renderer/glm5_next/fixtures/glm_5_3_flash.jinja` and 8 files; associated commits `d14f72c7fe13`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 18 files, +4965/-59, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/zai-org/GLM-5.3.yaml` modified +36/-15 (51 lines); `recipes/models/zai-org/GLM-5.3-Flash.yaml` modified +32/-8 (40 lines); `rust/src/chat/src/renderer/glm5_next/fixtures/test_cases.json` added +3001/-0 (3001 lines); `rust/src/chat/src/renderer/glm5_next/encoding.rs` added +535/-0 (535 lines).
- Code diff details:
  - `recipes/models/zai-org/GLM-5.3.yaml` modified +36/-15 (51 lines)
  - `recipes/models/zai-org/GLM-5.3-Flash.yaml` modified +32/-8 (40 lines)
  - `rust/src/chat/src/renderer/glm5_next/fixtures/test_cases.json` added +3001/-0 (3001 lines)
  - `rust/src/chat/src/renderer/glm5_next/encoding.rs` added +535/-0 (535 lines)
  - `rust/src/chat/src/renderer/glm5_next/tests.rs` added +492/-0 (492 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/zai-org/GLM-5.3.yaml` modified +36/-15; `recipes/models/zai-org/GLM-5.3-Flash.yaml` modified +32/-8
  - other: `rust/src/chat/src/renderer/glm5_next/fixtures/test_cases.json` added +3001/-0; `rust/src/chat/src/renderer/glm5_next/encoding.rs` added +535/-0; `rust/src/chat/src/renderer/glm5_next/tests.rs` added +492/-0; `rust/src/chat/src/renderer/glm5_next/fixtures/glm_5_3_flash.jinja` added +257/-0; `rust/src/chat/src/renderer/glm5_next/fixtures/glm_5_3.jinja` added +251/-0; `rust/src/chat/src/renderer/glm5_next/mod.rs` added +74/-0
- Risk and verification: The matched documentation or recipe is in `recipes/models/zai-org/GLM-5.3.yaml`, `recipes/models/zai-org/GLM-5.3-Flash.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #61614 - [Perf][GLM-5.3-Flash] Update FlashKDA pin, consume row-strided QKV directly

- Link: https://github.com/vllm-project/vllm/pull/61614
- Status/date: merged / 2026-10-31
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/common/kda.py`; associated commits `602811546b03`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +6/-5, 26 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/common/kda.py` modified +5/-4 (9 lines); hunks: -424,11 +424,12 @@ def _flashkda_prefill(; symbols: _flashkda_prefill, touching `_flashkda_prefill`.
- Code diff details:
  - `vllm/models/glm5next/common/kda.py` modified +5/-4 (9 lines); hunks: -424,11 +424,12 @@ def _flashkda_prefill(; symbols: _flashkda_prefill
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/common/kda.py
@@ -424,11 +424,12 @@ def _flashkda_prefill(
-        # FlashKDA hardcodes dense q/k/v/g strides; beta may be row-strided.
+        # FlashKDA accepts row-strided q/k/v (contiguous H/D rows, aligned
+        # token stride), so the packed q|k|v views are passed without a copy.
-            q.contiguous(),
-            k.contiguous(),
-            v.contiguous(),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/common/kda.py` modified +5/-4
- Risk and verification: Runtime changes concentrate in `vllm/models/glm5next/common/kda.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #60919 - [JIT][ROCm] Fully warmup GLM-5.3-Flash

- Link: https://github.com/vllm-project/vllm/pull/60919
- Status/date: merged / 2026-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/amd/ops/kpool_compress.py`, `vllm/models/glm5next/amd/sparse_indexer.py`, `vllm/models/glm5next/common/kda.py`; associated commits `beaa72618e3b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +310/-47, 531 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/amd/ops/kpool_compress.py` modified +151/-28 (179 lines); hunks: -12,8 +12,16; -68,7 +76,7 @@ def _hadamard128(x):; symbols: _hadamard128, _kpool_softmax_rotate_write_cache_kernel, _kpool_compress_warmup_inputs, kpool_compress_dispatch, touching `_hadamard128, _kpool_softmax_rotate_write_cache_kernel, _kpool_compress_warmup_inputs`; `vllm/models/glm5next/amd/sparse_indexer.py` modified +16/-0 (16 lines); hunks: -754,6 +754,22 @@ def __init__(; symbols: __init__, forward_hip, touching `__init__, forward_hip`; `vllm/models/glm5next/common/kda.py` modified +6/-0 (6 lines); hunks: -48,6 +48,7; -358,6 +359,11 @@ def _a_log_weight_loader(param, loaded_weight):; symbols: _a_log_weight_loader, touching `_a_log_weight_loader`.
- Code diff details:
  - `vllm/models/glm5next/amd/ops/kpool_compress.py` modified +151/-28 (179 lines); hunks: -12,8 +12,16; -68,7 +76,7 @@ def _hadamard128(x):; symbols: _hadamard128, _kpool_softmax_rotate_write_cache_kernel, _kpool_compress_warmup_inputs, kpool_compress_dispatch
  - `vllm/models/glm5next/amd/sparse_indexer.py` modified +16/-0 (16 lines); hunks: -754,6 +754,22 @@ def __init__(; symbols: __init__, forward_hip
  - `vllm/models/glm5next/common/kda.py` modified +6/-0 (6 lines); hunks: -48,6 +48,7; -358,6 +359,11 @@ def _a_log_weight_loader(param, loaded_weight):; symbols: _a_log_weight_loader
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/amd/ops/kpool_compress.py
@@ -12,8 +12,16 @@
+from typing import Any
+from vllm.model_executor.warmup.jit_warmup_triton_helper import (
+    DispatchSpec,
+    TritonWarmupTensor,
+    triton_kernel_dispatcher_with_warmup,
+    triton_ptr_range,
diff -- vllm/models/glm5next/amd/sparse_indexer.py
@@ -754,6 +754,22 @@ def __init__(
+        model_config = cfg.model_config if cfg is not None else None
+        hf_config = model_config.hf_text_config if model_config is not None else None
+        index_kpool = getattr(hf_config, "index_kpool", None) or 1
+        if index_kpool > 1:
+            kpool_ops.kpool_compress_dispatch.register_warmup(
+                k_cache=k_cache,
diff -- vllm/models/glm5next/common/kda.py
@@ -48,6 +48,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/amd/ops/kpool_compress.py` modified +151/-28; `vllm/models/glm5next/amd/sparse_indexer.py` modified +16/-0; `vllm/models/glm5next/common/kda.py` modified +6/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/glm5next/amd/ops/kpool_compress.py`, `vllm/models/glm5next/amd/sparse_indexer.py`, `vllm/models/glm5next/common/kda.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #60895 - [Perf][GLM-5.3-Flash] DeepGEMM FP8 MegaMoE with fused shared experts

- Link: https://github.com/vllm-project/vllm/pull/60895
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/glm5next/test_mega_moe.py`, `vllm/models/glm5next/common/model.py`, `vllm/models/glm5next/common/mtp.py`, `vllm/models/glm5next/nvidia/mega_moe.py`; associated commits `7e3c015543a3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +656/-3, 779 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/glm5next/test_mega_moe.py` added +277/-0 (277 lines); hunks: -0,0 +1,277; symbols: sm100_mega_moe_layout, _block_fp8, _dequant_block, _dequant_ue8m0, touching `sm100_mega_moe_layout, _block_fp8, _dequant_block`; `vllm/models/glm5next/nvidia/mega_moe.py` added +228/-0 (228 lines); hunks: -0,0 +1,228; symbols: Glm5NextMegaMoEExperts, __init__, _fusable_shared_experts, _create_weights, touching `Glm5NextMegaMoEExperts, __init__, _fusable_shared_experts`; `vllm/models/glm5next/common/model.py` modified +110/-3 (113 lines); hunks: -9,7 +9,8; -24,6 +25,9; symbols: __init__, _init_mega_moe_experts, finalize_mega_moe_weights, touching `__init__, _init_mega_moe_experts, finalize_mega_moe_weights`; `vllm/models/glm5next/common/mtp.py` modified +15/-0 (15 lines); hunks: -8,6 +8,7; -211,6 +212,9 @@ def get_top_tokens(; symbols: get_top_tokens, Glm5NextMTP, __init__, load_weights, touching `get_top_tokens, Glm5NextMTP, __init__`.
- Code diff details:
  - `tests/models/glm5next/test_mega_moe.py` added +277/-0 (277 lines); hunks: -0,0 +1,277; symbols: sm100_mega_moe_layout, _block_fp8, _dequant_block, _dequant_ue8m0
  - `vllm/models/glm5next/nvidia/mega_moe.py` added +228/-0 (228 lines); hunks: -0,0 +1,228; symbols: Glm5NextMegaMoEExperts, __init__, _fusable_shared_experts, _create_weights
  - `vllm/models/glm5next/common/model.py` modified +110/-3 (113 lines); hunks: -9,7 +9,8; -24,6 +25,9; symbols: __init__, _init_mega_moe_experts, finalize_mega_moe_weights
  - `vllm/models/glm5next/common/mtp.py` modified +15/-0 (15 lines); hunks: -8,6 +8,7; -211,6 +212,9 @@ def get_top_tokens(; symbols: get_top_tokens, Glm5NextMTP, __init__, load_weights
- Key code excerpts:

```diff
diff -- tests/models/glm5next/test_mega_moe.py
@@ -0,0 +1,277 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""GLM-5.3-Flash MegaMoE: block-FP8 checkpoint shards requantized to the
+MXFP8 MegaMoE kernel layout."""
+from types import SimpleNamespace
+import pytest
diff -- vllm/models/glm5next/nvidia/mega_moe.py
@@ -0,0 +1,228 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""GLM-5.3-Flash adapter for the DeepGEMM MegaMoE kernel."""
+import torch
+from torch import nn
+from vllm.config import VllmConfig
diff -- vllm/models/glm5next/common/model.py
@@ -9,7 +9,8 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/glm5next/test_mega_moe.py` added +277/-0
  - runtime: `vllm/models/glm5next/nvidia/mega_moe.py` added +228/-0; `vllm/models/glm5next/common/model.py` modified +110/-3; `vllm/models/glm5next/common/mtp.py` modified +15/-0
- Risk and verification: The selected diff files include tests in `tests/models/glm5next/test_mega_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65968 - [Docs][ROCm] Fix stale AMD recipe images for GLM-5 and GLM-5.1

- Link: https://github.com/vllm-project/vllm/pull/65968
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/zai-org/GLM-5.1.yaml`, `recipes/models/zai-org/GLM-5.yaml`; associated commits `a7809d0cc5ba`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 2 files, +8/-17, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/zai-org/GLM-5.1.yaml` modified +4/-9 (13 lines); `recipes/models/zai-org/GLM-5.yaml` modified +4/-8 (12 lines).
- Code diff details:
  - `recipes/models/zai-org/GLM-5.1.yaml` modified +4/-9 (13 lines)
  - `recipes/models/zai-org/GLM-5.yaml` modified +4/-8 (12 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/zai-org/GLM-5.1.yaml` modified +4/-9; `recipes/models/zai-org/GLM-5.yaml` modified +4/-8
- Risk and verification: The matched documentation or recipe is in `recipes/models/zai-org/GLM-5.1.yaml`, `recipes/models/zai-org/GLM-5.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #65778 - [Bugfix][Multimodal] Fix FlashInfer ViT attention for GLM-4.1V, GLM-OCR and GLM-5.3-Flash

- Link: https://github.com/vllm-project/vllm/pull/65778
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/common/multimodal.py`; associated commits `4bfcd5d65fa8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +60/-8, 215 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/common/multimodal.py` modified +20/-1 (21 lines); hunks: -193,6 +193,7 @@ def forward(; -211,7 +212,9 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/models/glm5next/common/multimodal.py` modified +20/-1 (21 lines); hunks: -193,6 +193,7 @@ def forward(; -211,7 +212,9 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/common/multimodal.py
@@ -193,6 +193,7 @@ def forward(
+        sequence_lengths: torch.Tensor | None = None,  # Only used for FlashInfer
@@ -211,7 +212,9 @@ def forward(
-        q, k, v = (rearrange(t, "s b ... -> b s ...").contiguous() for t in (q, k, v))
+        q, k = (rearrange(t, "s b ... -> b s ...").contiguous() for t in (q, k))
+        # Keep v a view into qkv, as FlashInfer's cu_seqlens expect.
+        v = rearrange(v, "s b ... -> b s ...")
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/common/multimodal.py` modified +20/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/glm5next/common/multimodal.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #66616 - [CI] Fit the GLM-5.2 TP1-PCP4 eval's KV cache on B200

- Link: https://github.com/vllm-project/vllm/pull/66616
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `tests/evals/gsm8k/configs/GLM-5.2-NVFP4-TP1-PCP4-EP.yaml`; associated commits `80362712b979`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +3/-1, 14 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/evals/gsm8k/configs/GLM-5.2-NVFP4-TP1-PCP4-EP.yaml` modified +3/-1 (4 lines); hunks: -3,10 +3,12 @@ accuracy_threshold: 0.90.
- Code diff details:
  - `tests/evals/gsm8k/configs/GLM-5.2-NVFP4-TP1-PCP4-EP.yaml` modified +3/-1 (4 lines); hunks: -3,10 +3,12 @@ accuracy_threshold: 0.90
- Key code excerpts:

```diff
diff -- tests/evals/gsm8k/configs/GLM-5.2-NVFP4-TP1-PCP4-EP.yaml
@@ -3,10 +3,12 @@ accuracy_threshold: 0.90
+# The extensible KV cache keeps 1.75x the profiled activation peak free. At
+# 32,768 batched tokens that peak (26.8 GiB) leaves no KV cache on a B200.
-  --max-num-batched-tokens 32768
+  --max-num-batched-tokens 16384
```

- Extracted files (not manually reviewed):
  - tests: `tests/evals/gsm8k/configs/GLM-5.2-NVFP4-TP1-PCP4-EP.yaml` modified +3/-1
- Risk and verification: The selected diff files include tests in `tests/evals/gsm8k/configs/GLM-5.2-NVFP4-TP1-PCP4-EP.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #66321 - [ROCm][CI] Support prefill context parallel for GLM-5.2 sparse MLA and mirror LM Eval PCP

- Link: https://github.com/vllm-project/vllm/pull/66321
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `tests/evals/gsm8k/configs/GLM-5.2-MXFP4-TP1-PCP4-EP-ROCm.yaml`, `tests/evals/gsm8k/configs/GLM-5.2-MXFP4-TP2-PCP2-EP-ROCm.yaml`; associated commits `ef5f913afdf2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +119/-6, 256 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/evals/gsm8k/configs/GLM-5.2-MXFP4-TP2-PCP2-EP-ROCm.yaml` added +18/-0 (18 lines); hunks: -0,0 +1,18; `tests/evals/gsm8k/configs/GLM-5.2-MXFP4-TP1-PCP4-EP-ROCm.yaml` added +17/-0 (17 lines); hunks: -0,0 +1,17; `vllm/models/deepseek_v32/amd/rocm.py` modified +28/-6 (34 lines); hunks: -59,7 +59,7 @@ def __init__(self, vllm_config, config, prefix, topk_indices_b...; -115,11 +115,12 @@ def _run_indexer(; symbols: __init__, _run_indexer, _build_q_for_attn, _fused_attention, touching `__init__, _run_indexer, _build_q_for_attn`; `vllm/model_executor/layers/sparse_attn_indexer.py` modified +2/-0 (2 lines); hunks: -1426,6 +1426,8 @@ def forward_hip(; symbols: forward_hip, touching `forward_hip`.
- Code diff details:
  - `tests/evals/gsm8k/configs/GLM-5.2-MXFP4-TP2-PCP2-EP-ROCm.yaml` added +18/-0 (18 lines); hunks: -0,0 +1,18
  - `tests/evals/gsm8k/configs/GLM-5.2-MXFP4-TP1-PCP4-EP-ROCm.yaml` added +17/-0 (17 lines); hunks: -0,0 +1,17
  - `vllm/models/deepseek_v32/amd/rocm.py` modified +28/-6 (34 lines); hunks: -59,7 +59,7 @@ def __init__(self, vllm_config, config, prefix, topk_indices_b...; -115,11 +115,12 @@ def _run_indexer(; symbols: __init__, _run_indexer, _build_q_for_attn, _fused_attention
  - `vllm/model_executor/layers/sparse_attn_indexer.py` modified +2/-0 (2 lines); hunks: -1426,6 +1426,8 @@ def forward_hip(; symbols: forward_hip
  - `vllm/v1/attention/ops/rocm_aiter_mla_sparse.py` modified +18/-0 (18 lines); hunks: -13,13 +13,15; -1326,6 +1328,8 @@ def rocm_aiter_sparse_attn_indexer_fake(; symbols: rocm_aiter_sparse_attn_indexer_fake, rocm_aiter_sparse_attn_indexer
- Key code excerpts:

```diff
diff -- tests/evals/gsm8k/configs/GLM-5.2-MXFP4-TP2-PCP2-EP-ROCm.yaml
@@ -0,0 +1,18 @@
+model_name: "amd/GLM-5.2-MXFP4"
+accuracy_threshold: 0.90
+num_questions: 1319
+num_fewshot: 5
+max_concurrency: 100
+startup_max_wait_seconds: 2400
diff -- tests/evals/gsm8k/configs/GLM-5.2-MXFP4-TP1-PCP4-EP-ROCm.yaml
@@ -0,0 +1,17 @@
+model_name: "amd/GLM-5.2-MXFP4"
+accuracy_threshold: 0.90
+num_questions: 1319
+num_fewshot: 5
+max_concurrency: 100
+startup_max_wait_seconds: 2400
diff -- vllm/models/deepseek_v32/amd/rocm.py
@@ -59,7 +59,7 @@ def __init__(self, vllm_config, config, prefix, topk_indices_buffer=None):
```

- Extracted files (not manually reviewed):
  - tests: `tests/evals/gsm8k/configs/GLM-5.2-MXFP4-TP2-PCP2-EP-ROCm.yaml` added +18/-0; `tests/evals/gsm8k/configs/GLM-5.2-MXFP4-TP1-PCP4-EP-ROCm.yaml` added +17/-0
  - runtime: `vllm/models/deepseek_v32/amd/rocm.py` modified +28/-6; `vllm/model_executor/layers/sparse_attn_indexer.py` modified +2/-0; `vllm/v1/attention/ops/rocm_aiter_mla_sparse.py` modified +18/-0
- Risk and verification: The selected diff files include tests in `tests/evals/gsm8k/configs/GLM-5.2-MXFP4-TP2-PCP2-EP-ROCm.yaml`, `tests/evals/gsm8k/configs/GLM-5.2-MXFP4-TP1-PCP4-EP-ROCm.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #63102 - [Perf][GLM-5.3-Flash] Specialized decode for GB300 TP4

- Link: https://github.com/vllm-project/vllm/pull/63102
- Status/date: merged / 2026-11-10
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/zai-org/GLM-5.3-Flash.yaml`, `tests/models/glm5next/test_specialized_decode_all_reduce_norm.py`, `tests/models/glm5next/test_specialized_decode_ar_mhc.py`, `tests/models/glm5next/test_specialized_decode_dense_mlp.py`, `tests/models/glm5next/test_specialized_decode_dsa_attention.py` and 44 files; associated commits `ade4feed90d9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 45 files, +12906/-11, 13166 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/nvidia/specialized_decode/grouped_moe.py` added +1290/-0 (1290 lines); hunks: -0,0 +1,1290; symbols: _umma, _atomic_add, _red_add, _atomic_inc, touching `_umma, _atomic_add, _red_add`; `vllm/models/glm5next/nvidia/specialized_decode/all_reduce_mhc.py` added +1231/-0 (1231 lines); hunks: -0,0 +1,1231; symbols: _gmem_ptr, _sigmoid, _rcp, _PublishDeviceKernel, touching `_gmem_ptr, _sigmoid, _rcp`; `vllm/models/glm5next/nvidia/specialized_decode/cutedsl/primitives.py` added +932/-0 (932 lines); hunks: -0,0 +1,932; symbols: ptx, asm, wrap, op, touching `ptx, asm, wrap`; `vllm/models/glm5next/nvidia/specialized_decode/kda_split.py` added +843/-0 (843 lines); hunks: -0,0 +1,843; symbols: reciprocal_guess, reciprocal_rn, sigmoids, advance, touching `reciprocal_guess, reciprocal_rn, sigmoids`.
- Code diff details:
  - `vllm/models/glm5next/nvidia/specialized_decode/grouped_moe.py` added +1290/-0 (1290 lines); hunks: -0,0 +1,1290; symbols: _umma, _atomic_add, _red_add, _atomic_inc
  - `vllm/models/glm5next/nvidia/specialized_decode/all_reduce_mhc.py` added +1231/-0 (1231 lines); hunks: -0,0 +1,1231; symbols: _gmem_ptr, _sigmoid, _rcp, _PublishDeviceKernel
  - `vllm/models/glm5next/nvidia/specialized_decode/cutedsl/primitives.py` added +932/-0 (932 lines); hunks: -0,0 +1,932; symbols: ptx, asm, wrap, op
  - `vllm/models/glm5next/nvidia/specialized_decode/kda_split.py` added +843/-0 (843 lines); hunks: -0,0 +1,843; symbols: reciprocal_guess, reciprocal_rn, sigmoids, advance
  - `vllm/models/glm5next/nvidia/specialized_decode/kpool.py` added +775/-0 (775 lines); hunks: -0,0 +1,775; symbols: _exp, _fma, _add, _div
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/nvidia/specialized_decode/grouped_moe.py
@@ -0,0 +1,1290 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Routed experts plus the shared expert of 8-64 decode tokens as one persistent
+kernel, grouped by expert, on the TRTLLM-Gen FP8 weights (see `mega_moe`).
+One CTA per SM. CTA `t` routes and quantizes token `t` into a global plan;
+every CTA then cuts the routes into units of up to 16 tokens of one expert (the
diff -- vllm/models/glm5next/nvidia/specialized_decode/all_reduce_mhc.py
@@ -0,0 +1,1231 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Lamport TP all-reduce fused with GLM-5.3-Flash's mHC sublayer boundary.
+A publish kernel multicasts each rank's partial sublayer output into a Lamport
+mailbox (DSV4.1's `AllReduceMHC` protocol). One cluster of CTAs per token
+then
diff -- vllm/models/glm5next/nvidia/specialized_decode/cutedsl/primitives.py
@@ -0,0 +1,932 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/nvidia/specialized_decode/grouped_moe.py` added +1290/-0; `vllm/models/glm5next/nvidia/specialized_decode/all_reduce_mhc.py` added +1231/-0; `vllm/models/glm5next/nvidia/specialized_decode/cutedsl/primitives.py` added +932/-0; `vllm/models/glm5next/nvidia/specialized_decode/kda_split.py` added +843/-0; `vllm/models/glm5next/nvidia/specialized_decode/kpool.py` added +775/-0; `vllm/models/glm5next/nvidia/specialized_decode/runtime/decode.py` added +662/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/glm5next/nvidia/specialized_decode/grouped_moe.py`, `vllm/models/glm5next/nvidia/specialized_decode/all_reduce_mhc.py`, `vllm/models/glm5next/nvidia/specialized_decode/cutedsl/primitives.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #67040 - [Perf][GLM-5.3] DeepGEMM BF16 MegaMoE for unquantized checkpoints

- Link: https://github.com/vllm-project/vllm/pull/67040
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/glm5next/test_mega_moe.py`, `vllm/models/glm5next/common/model.py`, `vllm/models/glm5next/nvidia/mega_moe.py`; associated commits `20ad1db3fe90`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +63/-25, 204 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/glm5next/test_mega_moe.py` modified +39/-11 (50 lines); hunks: -1,7 +1,7; -68,7 +68,7 @@ def test_requant_is_exact_for_power_of_two_block_scales():; symbols: test_requant_is_exact_for_power_of_two_block_scales, _experts, _load_shuffled, touching `test_requant_is_exact_for_power_of_two_block_scales, _experts, _load_shuffled`; `vllm/models/glm5next/nvidia/mega_moe.py` modified +16/-9 (25 lines); hunks: -8,6 +8,7; -23,13 +24,14; symbols: Glm5NextMegaMoEExperts, __init__, _fusable_shared_experts, touching `Glm5NextMegaMoEExperts, __init__, _fusable_shared_experts`; `vllm/models/glm5next/common/model.py` modified +8/-5 (13 lines); hunks: -357,7 +357,8 @@ def _init_mega_moe_experts(; -376,9 +377,9 @@ def _init_mega_moe_experts(; symbols: _init_mega_moe_experts, finalize_mega_moe_weights, forward, touching `_init_mega_moe_experts, finalize_mega_moe_weights, forward`.
- Code diff details:
  - `tests/models/glm5next/test_mega_moe.py` modified +39/-11 (50 lines); hunks: -1,7 +1,7; -68,7 +68,7 @@ def test_requant_is_exact_for_power_of_two_block_scales():; symbols: test_requant_is_exact_for_power_of_two_block_scales, _experts, _load_shuffled
  - `vllm/models/glm5next/nvidia/mega_moe.py` modified +16/-9 (25 lines); hunks: -8,6 +8,7; -23,13 +24,14; symbols: Glm5NextMegaMoEExperts, __init__, _fusable_shared_experts
  - `vllm/models/glm5next/common/model.py` modified +8/-5 (13 lines); hunks: -357,7 +357,8 @@ def _init_mega_moe_experts(; -376,9 +377,9 @@ def _init_mega_moe_experts(; symbols: _init_mega_moe_experts, finalize_mega_moe_weights, forward
- Key code excerpts:

```diff
diff -- tests/models/glm5next/test_mega_moe.py
@@ -1,7 +1,7 @@
-"""GLM-5.3-Flash MegaMoE: block-FP8 checkpoint shards requantized to the
-MXFP8 MegaMoE kernel layout."""
+"""GLM-5.3 MegaMoE: block-FP8 checkpoint shards requantized to the MXFP8
+MegaMoE kernel layout, and BF16 shards loaded as they are."""
@@ -68,7 +68,7 @@ def test_requant_is_exact_for_power_of_two_block_scales():
-def _experts() -> Glm5NextMegaMoEExperts:
diff -- vllm/models/glm5next/nvidia/mega_moe.py
@@ -8,6 +8,7 @@
+    MEGA_MOE_BF16,
@@ -23,13 +24,14 @@
-    """MXFP8 MegaMoE experts loaded from GLM-5.3-Flash's block-FP8 checkpoint.
-    The checkpoint stores E4M3 weights with one float32 scale per
-    `weight_block_size` block; the kernel takes power-of-two UE8M0 scales per
-    1x32. Loading writes each weight shard straight into the kernel layout and
diff -- vllm/models/glm5next/common/model.py
@@ -357,7 +357,8 @@ def _init_mega_moe_experts(
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/glm5next/test_mega_moe.py` modified +39/-11
  - runtime: `vllm/models/glm5next/nvidia/mega_moe.py` modified +16/-9; `vllm/models/glm5next/common/model.py` modified +8/-5
- Risk and verification: The selected diff files include tests in `tests/models/glm5next/test_mega_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65521 - [Perf][mHC] use FlashInfer mega mHC for MHCFusedPostPreOp (GLM-5.3-Fl…

- Link: https://github.com/vllm-project/vllm/pull/65521
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/common/model.py`; associated commits `3de0b48c8513`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +790/-0, 885 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/common/model.py` modified +91/-0 (91 lines); hunks: -19,6 +19,11; -114,6 +119,11; symbols: get_sparse_topk_buffer_width, __init__, _load_hc_attn_fn, touching `get_sparse_topk_buffer_width, __init__, _load_hc_attn_fn`.
- Code diff details:
  - `vllm/models/glm5next/common/model.py` modified +91/-0 (91 lines); hunks: -19,6 +19,11; -114,6 +119,11; symbols: get_sparse_topk_buffer_width, __init__, _load_hc_attn_fn
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/common/model.py
@@ -19,6 +19,11 @@
+from vllm.model_executor.kernels.mhc.flashinfer_mega import (
+    MEGA_MHC_KERNEL,
+    mega_mhc_supported,
+    split_mhc_fn,
+)
@@ -114,6 +119,11 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/common/model.py` modified +91/-0
- Risk and verification: Runtime changes concentrate in `vllm/models/glm5next/common/model.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #67099 - [GLM-5.3-Flash Perf] Enable `latency_specialized` by default, 27.0% E2E Throughput improvement

- Link: https://github.com/vllm-project/vllm/pull/67099
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py`; associated commits `02981a8f53fe`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +34/-8, 84 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py` modified +34/-8 (42 lines); hunks: -1,7 +1,7; -19,15 +19,20 @@ class DecodeConfig:; symbols: DecodeConfig, specialized_decode_config, unsupported, touching `DecodeConfig, specialized_decode_config, unsupported`.
- Code diff details:
  - `vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py` modified +34/-8 (42 lines); hunks: -1,7 +1,7; -19,15 +19,20 @@ class DecodeConfig:; symbols: DecodeConfig, specialized_decode_config, unsupported
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py
@@ -1,7 +1,7 @@
-GB300 TP4, enabled by `additional_config={"decode_backend": "latency_specialized"}`.
+GB300 TP4, enabled by default; `decode_backend=stock` disables it.
@@ -19,15 +19,20 @@ class DecodeConfig:
-    Raises when the specialized decode is requested for an unsupported deployment."""
+    Auto falls back for unsupported deployments; latency_specialized raises."""
-    backend = extra.get("decode_backend", "auto") if isinstance(extra, dict) else "auto"
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py` modified +34/-8
- Risk and verification: Runtime changes concentrate in `vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #67104 - [GLM-5.3-Flash Perf] Skip unused MTP post-attention rows, 4.2% E2E throughput improvement

- Link: https://github.com/vllm-project/vllm/pull/67104
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/nvidia/specialized_decode/runtime/decode.py`, `vllm/models/glm5next/nvidia/specialized_decode/runtime/draft.py`; associated commits `778f0fe60024`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +22/-9, 94 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/nvidia/specialized_decode/runtime/decode.py` modified +14/-7 (21 lines); hunks: -105,7 +105,7 @@ class LayerStages:; -115,6 +115,11 @@ def _build_mega(self) -> dict[int, Any]:; symbols: LayerStages, _build_mega, _build_dense, touching `LayerStages, _build_mega, _build_dense`; `vllm/models/glm5next/nvidia/specialized_decode/runtime/draft.py` modified +4/-2 (6 lines); hunks: -86,7 +86,7 @@ def __init__(self, predictor, config):; -223,7 +223,9 @@ def run(; symbols: __init__, run, touching `__init__, run`.
- Code diff details:
  - `vllm/models/glm5next/nvidia/specialized_decode/runtime/decode.py` modified +14/-7 (21 lines); hunks: -105,7 +105,7 @@ class LayerStages:; -115,6 +115,11 @@ def _build_mega(self) -> dict[int, Any]:; symbols: LayerStages, _build_mega, _build_dense
  - `vllm/models/glm5next/nvidia/specialized_decode/runtime/draft.py` modified +4/-2 (6 lines); hunks: -86,7 +86,7 @@ def __init__(self, predictor, config):; -223,7 +223,9 @@ def run(; symbols: __init__, run
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/nvidia/specialized_decode/runtime/decode.py
@@ -105,7 +105,7 @@ class LayerStages:
-    def _build_mega(self) -> dict[int, Any]:
+    def _build_mega(self, prefill_q: int = 1) -> dict[int, Any]:
@@ -115,6 +115,11 @@ def _build_mega(self) -> dict[int, Any]:
+        if prefill_q > 1:
+            # only prune when requests rows > 1, eg. MTP 5-> prefill_q = 6
+            for sizes in (per_route_tokens, grouped_tokens):
diff -- vllm/models/glm5next/nvidia/specialized_decode/runtime/draft.py
@@ -86,7 +86,7 @@ def __init__(self, predictor, config):
-            self.mega = self._build_mega()
+            self.mega = self._build_mega(prefill_q=self.q)
@@ -223,7 +223,9 @@ def run(
-            x, partial = self.mlp(layer, x)
+            x, partial = self.mlp(
+                layer, x, moe_policy_tokens=tokens if rows is not None else None
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/nvidia/specialized_decode/runtime/decode.py` modified +14/-7; `vllm/models/glm5next/nvidia/specialized_decode/runtime/draft.py` modified +4/-2
- Risk and verification: Runtime changes concentrate in `vllm/models/glm5next/nvidia/specialized_decode/runtime/decode.py`, `vllm/models/glm5next/nvidia/specialized_decode/runtime/draft.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #61243 - [HiSparse] GLM-5.3-Flash support

- Link: https://github.com/vllm-project/vllm/pull/61243
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/amd/ops/kpool_compress.py`, `vllm/models/glm5next/nvidia/ops/kpool_compress.py`; associated commits `df8c0296af83`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 30 files, +689/-94, 1479 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/amd/ops/kpool_compress.py` modified +7/-5 (12 lines); hunks: -877,7 +877,7 @@ def append_tail_to_topk(; -931,17 +931,19 @@ def _expand_pools_and_append_tail_kernel(; symbols: append_tail_to_topk, _expand_pools_and_append_tail_kernel, touching `append_tail_to_topk, _expand_pools_and_append_tail_kernel`; `vllm/models/glm5next/nvidia/ops/kpool_compress.py` modified +7/-5 (12 lines); hunks: -828,7 +828,7 @@ def append_tail_to_topk(; -883,17 +883,19 @@ def _expand_pools_and_append_tail_kernel(; symbols: append_tail_to_topk, _expand_pools_and_append_tail_kernel, touching `append_tail_to_topk, _expand_pools_and_append_tail_kernel`.
- Code diff details:
  - `vllm/models/glm5next/amd/ops/kpool_compress.py` modified +7/-5 (12 lines); hunks: -877,7 +877,7 @@ def append_tail_to_topk(; -931,17 +931,19 @@ def _expand_pools_and_append_tail_kernel(; symbols: append_tail_to_topk, _expand_pools_and_append_tail_kernel
  - `vllm/models/glm5next/nvidia/ops/kpool_compress.py` modified +7/-5 (12 lines); hunks: -828,7 +828,7 @@ def append_tail_to_topk(; -883,17 +883,19 @@ def _expand_pools_and_append_tail_kernel(; symbols: append_tail_to_topk, _expand_pools_and_append_tail_kernel
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/amd/ops/kpool_compress.py
@@ -877,7 +877,7 @@ def append_tail_to_topk(
-    history_len = n_cols
+    history_len = tail_start.clamp(max=n_cols)[:, None]
@@ -931,17 +931,19 @@ def _expand_pools_and_append_tail_kernel(
+    # The tail follows the selected pools: valid entries must form a prefix.
+    history_len = tl.minimum(tail_start, topk)
-    # History region [0, topk): expand selected pool g = cols // POOL_SIZE.
diff -- vllm/models/glm5next/nvidia/ops/kpool_compress.py
@@ -828,7 +828,7 @@ def append_tail_to_topk(
-    history_len = n_cols
+    history_len = tail_start.clamp(max=n_cols)[:, None]
@@ -883,17 +883,19 @@ def _expand_pools_and_append_tail_kernel(
+    # The tail follows the selected pools: valid entries must form a prefix.
+    history_len = tl.minimum(tail_start, topk)
-    # History region [0, topk): expand selected pool g = cols // POOL_SIZE.
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/amd/ops/kpool_compress.py` modified +7/-5; `vllm/models/glm5next/nvidia/ops/kpool_compress.py` modified +7/-5
- Risk and verification: Runtime changes concentrate in `vllm/models/glm5next/amd/ops/kpool_compress.py`, `vllm/models/glm5next/nvidia/ops/kpool_compress.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #67235 - [Kernel][GLM-5.3-Flash] Fused in-place q/k RMSNorm + RoPE and residual add inside RMSNorm

- Link: https://github.com/vllm-project/vllm/pull/67235
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/common/multimodal.py`; associated commits `7e4fc7cf4b9a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +45/-43, 161 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/common/multimodal.py` modified +45/-43 (88 lines); hunks: -13,6 +13,7; -31,7 +32,6; symbols: __init__, split_qkv, forward, touching `__init__, split_qkv, forward`.
- Code diff details:
  - `vllm/models/glm5next/common/multimodal.py` modified +45/-43 (88 lines); hunks: -13,6 +13,7; -31,7 +32,6; symbols: __init__, split_qkv, forward
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/common/multimodal.py
@@ -13,6 +13,7 @@
+from vllm import _custom_ops as ops
@@ -31,7 +32,6 @@
-from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb
@@ -44,7 +44,6 @@
-from vllm.models.common.ops import fused_q_kv_rmsnorm
@@ -172,7 +171,6 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/common/multimodal.py` modified +45/-43
- Risk and verification: Runtime changes concentrate in `vllm/models/glm5next/common/multimodal.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #66219 - [ROCm][Perf][GLM-5.3-Flash] Keep the fused gated RMSNorm for the KDA o_norm

- Link: https://github.com/vllm-project/vllm/pull/66219
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/glm5next/test_kda_o_norm.py`, `vllm/models/glm5next/common/kda.py`; associated commits `18480131cde3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +77/-2, 107 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/glm5next/test_kda_o_norm.py` added +37/-0 (37 lines); hunks: -0,0 +1,37; symbols: test_o_norm_kernel_with_custom_ops_off, touching `test_o_norm_kernel_with_custom_ops_off`; `vllm/models/glm5next/common/kda.py` modified +5/-1 (6 lines); hunks: -310,7 +310,11 @@ def __init__(; symbols: __init__, touching `__init__`; `vllm/third_party/flash_linear_attention/ops/kda.py` modified +2/-1 (3 lines); hunks: -463,9 +463,10 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tests/models/glm5next/test_kda_o_norm.py` added +37/-0 (37 lines); hunks: -0,0 +1,37; symbols: test_o_norm_kernel_with_custom_ops_off
  - `vllm/models/glm5next/common/kda.py` modified +5/-1 (6 lines); hunks: -310,7 +310,11 @@ def __init__(; symbols: __init__
  - `vllm/third_party/flash_linear_attention/ops/kda.py` modified +2/-1 (3 lines); hunks: -463,9 +463,10 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- tests/models/glm5next/test_kda_o_norm.py
@@ -0,0 +1,37 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""On ROCm, GLM-5.3-Flash's KDA output norm runs the fused gated-RMSNorm kernel."""
+from types import SimpleNamespace
+import torch
+from transformers import Glm5NextTextConfig
diff -- vllm/models/glm5next/common/kda.py
@@ -310,7 +310,11 @@ def __init__(
-        self.o_norm = FusedRMSNormGated(self.head_dim, activation="sigmoid")
+        self.o_norm = FusedRMSNormGated(
+            self.head_dim,
+            activation="sigmoid",
+            enforce_enable=current_platform.is_rocm(),
+        )
diff -- vllm/third_party/flash_linear_attention/ops/kda.py
@@ -463,9 +463,10 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/glm5next/test_kda_o_norm.py` added +37/-0
  - runtime: `vllm/models/glm5next/common/kda.py` modified +5/-1; `vllm/third_party/flash_linear_attention/ops/kda.py` modified +2/-1
- Risk and verification: The selected diff files include tests in `tests/models/glm5next/test_kda_o_norm.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #67194 - [Perf][GLM-5.3] build eager attention metadata on the host for ViT

- Link: https://github.com/vllm-project/vllm/pull/67194
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/common/multimodal.py`; associated commits `eed3ad5edf35`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +9/-46, 82 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/common/multimodal.py` modified +9/-46 (55 lines); hunks: -486,19 +486,6 @@ def rot_pos_emb(; -575,40 +562,16 @@ def forward(; symbols: rot_pos_emb, compute_attn_mask_seqlen, prepare_encoder_metadata, forward, touching `rot_pos_emb, compute_attn_mask_seqlen, prepare_encoder_metadata`.
- Code diff details:
  - `vllm/models/glm5next/common/multimodal.py` modified +9/-46 (55 lines); hunks: -486,19 +486,6 @@ def rot_pos_emb(; -575,40 +562,16 @@ def forward(; symbols: rot_pos_emb, compute_attn_mask_seqlen, prepare_encoder_metadata, forward
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/common/multimodal.py
@@ -486,19 +486,6 @@ def rot_pos_emb(
-    def compute_attn_mask_seqlen(
-        self,
-        cu_seqlens: torch.Tensor,
-    ) -> torch.Tensor | None:
-        max_seqlen = None
-        if self.attn_backend in {
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/common/multimodal.py` modified +9/-46
- Risk and verification: Runtime changes concentrate in `vllm/models/glm5next/common/multimodal.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #67237 - [Multimodal] Require Rust preprocessing for GLM-5.3-Flash

- Link: https://github.com/vllm-project/vllm/pull/67237
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/glm5next/test_epd_metadata.py`, `tests/models/multimodal/processing/test_glm5next.py`, `vllm/models/glm5next/common/model.py`, `vllm/models/glm5next/common/multimodal.py`; associated commits `7c869102912b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +265/-483, 943 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/processing/test_glm5next.py` modified +62/-385 (447 lines); hunks: -1,410 +1,90; -413,10 +93,7 @@ def _image_info(**kwargs):; symbols: _video_with_metadata, test_python_multimodal_initialization_requires_rust, test_glm5_metadata_only_roundtrip, test_glm5_raw_video_timestamps_follow_sampled_frames, touching `_video_with_metadata, test_python_multimodal_initialization_requires_rust, test_glm5_metadata_only_roundtrip`; `vllm/models/glm5next/common/multimodal.py` modified +155/-91 (246 lines); hunks: -1,24 +1,25; -33,9 +34,9; symbols: load_weights, Glm5NextProcessingInfo, get_hf_processor, _alignment_factor, touching `load_weights, Glm5NextProcessingInfo, get_hf_processor`; `tests/models/glm5next/test_epd_metadata.py` modified +13/-0 (13 lines); hunks: -8,6 +8,19; symbols: test_python_llm_requires_rust_for_multimodal, test_glm5_image_metadata_requires_ec_consumer, touching `test_python_llm_requires_rust_for_multimodal, test_glm5_image_metadata_requires_ec_consumer`; `vllm/models/glm5next/common/model.py` modified +5/-4 (9 lines); hunks: -72,7 +72,6; -108,8 +107,9; symbols: process_weights_after_loading, Glm5NextForConditionalGeneration, touching `process_weights_after_loading, Glm5NextForConditionalGeneration`.
- Code diff details:
  - `tests/models/multimodal/processing/test_glm5next.py` modified +62/-385 (447 lines); hunks: -1,410 +1,90; -413,10 +93,7 @@ def _image_info(**kwargs):; symbols: _video_with_metadata, test_python_multimodal_initialization_requires_rust, test_glm5_metadata_only_roundtrip, test_glm5_raw_video_timestamps_follow_sampled_frames
  - `vllm/models/glm5next/common/multimodal.py` modified +155/-91 (246 lines); hunks: -1,24 +1,25; -33,9 +34,9; symbols: load_weights, Glm5NextProcessingInfo, get_hf_processor, _alignment_factor
  - `tests/models/glm5next/test_epd_metadata.py` modified +13/-0 (13 lines); hunks: -8,6 +8,19; symbols: test_python_llm_requires_rust_for_multimodal, test_glm5_image_metadata_requires_ec_consumer
  - `vllm/models/glm5next/common/model.py` modified +5/-4 (9 lines); hunks: -72,7 +72,6; -108,8 +107,9; symbols: process_weights_after_loading, Glm5NextForConditionalGeneration
  - `vllm/config/model.py` modified +3/-1 (4 lines); hunks: -195,7 +195,9 @@ class ModelConfig:; symbols: ModelConfig
- Key code excerpts:

```diff
diff -- tests/models/multimodal/processing/test_glm5next.py
@@ -1,410 +1,90 @@
-"""Video placeholder accounting for GLM-5.3-Flash.
-`Glm4vProcessingInfo._construct_video_placeholder` emits one frame of
-placeholders per timestamp, so the timestamps returned by
-`_get_video_second_idx_glm46v` decide how many placeholders the prompt gets
-while `video_grid_thw` decides how many rows the vision tower produces. If
-the two disagree they collide in `_merge_multimodal_embeddings`, which raises
diff -- vllm/models/glm5next/common/multimodal.py
@@ -1,24 +1,25 @@
-"""GLM-5.3-Flash vision tower and multimodal processor."""
+"""GLM-5.3-Flash vision tower and encoder profiling inputs."""
-from typing import Any
-from transformers.video_utils import VideoMetadata
+from vllm import envs
+from vllm.config import SchedulerConfig
diff -- tests/models/glm5next/test_epd_metadata.py
@@ -8,6 +8,19 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/processing/test_glm5next.py` modified +62/-385; `tests/models/glm5next/test_epd_metadata.py` modified +13/-0
  - runtime: `vllm/models/glm5next/common/multimodal.py` modified +155/-91; `vllm/models/glm5next/common/model.py` modified +5/-4; `vllm/config/model.py` modified +3/-1
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/processing/test_glm5next.py`, `tests/models/glm5next/test_epd_metadata.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65706 - [Perf][GLM-5.3] Add FlashInfer warp split-K GEMMs to the SM107 low-latency table and fix q_b's M=1 fallback

- Link: https://github.com/vllm-project/vllm/pull/65706
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py`; associated commits `f538463a2e23`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +364/-55, 594 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py` modified +174/-54 (228 lines); hunks: -12,8 +12,10; -28,10 +30,14; symbols: GLM52ProjectionSpec, build_plan, _warp_splitk_rows, touching `GLM52ProjectionSpec, build_plan, _warp_splitk_rows`.
- Code diff details:
  - `vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py` modified +174/-54 (228 lines); hunks: -12,8 +12,10; -28,10 +30,14; symbols: GLM52ProjectionSpec, build_plan, _warp_splitk_rows
- Key code excerpts:

```diff
diff -- vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py
@@ -12,8 +12,10 @@
+import functools
+from collections.abc import Iterable
-from typing import Literal
+from typing import Any, Literal
@@ -28,10 +30,14 @@
+from vllm.model_executor.warmup.jit_warmup import VllmJitKernel, zip_inputs
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py` modified +174/-54
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #64373 - [Quantization][GLM-5.3] Let online quantization reach the BF16 attention projections

- Link: https://github.com/vllm-project/vllm/pull/64373
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/glm5next/test_online_quantization.py`, `vllm/models/glm5next/common/kda.py`, `vllm/models/glm5next/common/model.py`, `vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py`; associated commits `5f0f87e80ad3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +155/-13, 220 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/glm5next/test_online_quantization.py` added +107/-0 (107 lines); hunks: -0,0 +1,107; symbols: test_fp8_checkpoint_keeps_kda_projections_bf16, test_nvfp4_checkpoint_keeps_mtp_layer_bf16, touching `test_fp8_checkpoint_keeps_kda_projections_bf16, test_nvfp4_checkpoint_keeps_mtp_layer_bf16`; `vllm/models/glm5next/common/model.py` modified +42/-6 (48 lines); hunks: -4,6 +4,7; -82,6 +83,7; symbols: __init__, Glm5NextForConditionalGeneration, get_mamba_state_dtype_from_config, _fused_shared_expert_name, touching `__init__, Glm5NextForConditionalGeneration, get_mamba_state_dtype_from_config`; `vllm/models/glm5next/common/kda.py` modified +1/-7 (8 lines); hunks: -234,13 +234,7 @@ def __init__(; symbols: __init__, touching `__init__`; `vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py` modified +5/-0 (5 lines); hunks: -165,5 +165,10 @@ def unsupported(vllm_config) -> list[str]:; symbols: unsupported, touching `unsupported`.
- Code diff details:
  - `tests/models/glm5next/test_online_quantization.py` added +107/-0 (107 lines); hunks: -0,0 +1,107; symbols: test_fp8_checkpoint_keeps_kda_projections_bf16, test_nvfp4_checkpoint_keeps_mtp_layer_bf16
  - `vllm/models/glm5next/common/model.py` modified +42/-6 (48 lines); hunks: -4,6 +4,7; -82,6 +83,7; symbols: __init__, Glm5NextForConditionalGeneration, get_mamba_state_dtype_from_config, _fused_shared_expert_name
  - `vllm/models/glm5next/common/kda.py` modified +1/-7 (8 lines); hunks: -234,13 +234,7 @@ def __init__(; symbols: __init__
  - `vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py` modified +5/-0 (5 lines); hunks: -165,5 +165,10 @@ def unsupported(vllm_config) -> list[str]:; symbols: unsupported
- Key code excerpts:

```diff
diff -- tests/models/glm5next/test_online_quantization.py
@@ -0,0 +1,107 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""GLM-5.3-Flash checkpoints name their BF16 layers under `model.layers.N`; the
+quant config must still match them under vLLM's module names."""
+import pytest
+import torch
diff -- vllm/models/glm5next/common/model.py
@@ -4,6 +4,7 @@
+import regex as re
@@ -82,6 +83,7 @@
+    WeightsMapper,
@@ -513,7 +515,11 @@ def __init__(
-                quant_config=None,  # MLA projections run in BF16 (Glm5NextMLAAttention)
+                # FP8 / Quark checkpoints store the MLA projections in FP8, and
diff -- vllm/models/glm5next/common/kda.py
@@ -234,13 +234,7 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/glm5next/test_online_quantization.py` added +107/-0
  - runtime: `vllm/models/glm5next/common/model.py` modified +42/-6; `vllm/models/glm5next/common/kda.py` modified +1/-7; `vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py` modified +5/-0
- Risk and verification: The selected diff files include tests in `tests/models/glm5next/test_online_quantization.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #63544 - [Perf][GLM-5.3-Flash] KDA decode and prefill through FlashInfer

- Link: https://github.com/vllm-project/vllm/pull/63544
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/glm5next/test_kda_conv_weight_refit.py`, `tests/models/glm5next/test_kda_flashinfer.py`, `tests/models/glm5next/test_kda_recurrent.py`, `vllm/models/glm5next/common/kda.py`; associated commits `f3f612ecfa76`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +1035/-73, 1254 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/common/kda.py` modified +504/-72 (576 lines); hunks: -10,6 +10,7; -45,14 +46,26; symbols: _cast_sigmoid, _resolve_kda_prefill_backend, _fused_qkv_conv1d, _is_flashinfer_kda_prefill_supported, touching `_cast_sigmoid, _resolve_kda_prefill_backend, _fused_qkv_conv1d`; `tests/models/glm5next/test_kda_flashinfer.py` added +527/-0 (527 lines); hunks: -0,0 +1,527; symbols: model_dir, conv_state_layout, _make_layer, _require_flashinfer_decode, touching `model_dir, conv_state_layout, _make_layer`; `tests/models/glm5next/test_kda_recurrent.py` modified +2/-1 (3 lines); hunks: -316,6 +316,7 @@ def test_prefill_checkpoint_resumes_suffix(; -413,7 +414,7 @@ def run(qkv, g, b, slots, has_initial, checkpoint=None):; symbols: test_prefill_checkpoint_resumes_suffix, run, touching `test_prefill_checkpoint_resumes_suffix, run`; `tests/models/glm5next/test_kda_conv_weight_refit.py` modified +2/-0 (2 lines); hunks: -80,6 +80,7 @@ def _decode_layer(conv1d: nn.Module) -> kda.Glm5NextLinearAtte...; -122,6 +123,7 @@ def decode() -> torch.Tensor:; symbols: _decode_layer, decode, touching `_decode_layer, decode`.
- Code diff details:
  - `vllm/models/glm5next/common/kda.py` modified +504/-72 (576 lines); hunks: -10,6 +10,7; -45,14 +46,26; symbols: _cast_sigmoid, _resolve_kda_prefill_backend, _fused_qkv_conv1d, _is_flashinfer_kda_prefill_supported
  - `tests/models/glm5next/test_kda_flashinfer.py` added +527/-0 (527 lines); hunks: -0,0 +1,527; symbols: model_dir, conv_state_layout, _make_layer, _require_flashinfer_decode
  - `tests/models/glm5next/test_kda_recurrent.py` modified +2/-1 (3 lines); hunks: -316,6 +316,7 @@ def test_prefill_checkpoint_resumes_suffix(; -413,7 +414,7 @@ def run(qkv, g, b, slots, has_initial, checkpoint=None):; symbols: test_prefill_checkpoint_resumes_suffix, run
  - `tests/models/glm5next/test_kda_conv_weight_refit.py` modified +2/-0 (2 lines); hunks: -80,6 +80,7 @@ def _decode_layer(conv1d: nn.Module) -> kda.Glm5NextLinearAtte...; -122,6 +123,7 @@ def decode() -> torch.Tensor:; symbols: _decode_layer, decode
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/common/kda.py
@@ -10,6 +10,7 @@
+from vllm.logger import init_logger
@@ -45,14 +46,26 @@
+    refill_derived,
+from vllm.utils.flashinfer import (
+    flashinfer_fused_kda_decode,
+    flashinfer_packed_fused_kda_decode,
diff -- tests/models/glm5next/test_kda_flashinfer.py
@@ -0,0 +1,527 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""GLM-5.3-Flash KDA layers on FlashInfer's kernels: the fused decode (conv +
+SiLU, the recurrence and the gated RMSNorm in one launch) and the CuTe DSL
+chunked prefill.
+Each test runs the same layer, weights, caches and step once on the Triton
diff -- tests/models/glm5next/test_kda_recurrent.py
@@ -316,6 +316,7 @@ def test_prefill_checkpoint_resumes_suffix(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/common/kda.py` modified +504/-72
  - tests: `tests/models/glm5next/test_kda_flashinfer.py` added +527/-0; `tests/models/glm5next/test_kda_recurrent.py` modified +2/-1; `tests/models/glm5next/test_kda_conv_weight_refit.py` modified +2/-0
- Risk and verification: The selected diff files include tests in `tests/models/glm5next/test_kda_flashinfer.py`, `tests/models/glm5next/test_kda_recurrent.py`, `tests/models/glm5next/test_kda_conv_weight_refit.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #63910 - [ROCm][Perf][GLM-5.3-Flash] Drop int32/int64 copies in the kpool sparse indexer

- Link: https://github.com/vllm-project/vllm/pull/63910
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/amd/ops/kpool_compress.py`, `vllm/models/glm5next/amd/sparse_indexer.py`; associated commits `6f687a083636`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +140/-26, 290 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/amd/sparse_indexer.py` modified +42/-16 (58 lines); hunks: -293,7 +293,20 @@ def sparse_attn_indexer_kpool(; -431,26 +444,25 @@ def sparse_attn_indexer_kpool(; symbols: sparse_attn_indexer_kpool, touching `sparse_attn_indexer_kpool`; `vllm/models/glm5next/amd/ops/kpool_compress.py` modified +31/-8 (39 lines); hunks: -532,7 +532,7 @@ def _kpool_decode_update_batched_kernel(; -721,7 +721,8 @@ def kpool_decode_update_and_maybe_write_cache_batched(; symbols: _kpool_decode_update_batched_kernel, kpool_decode_update_and_maybe_write_cache_batched, append_tail_to_topk, _expand_pools_and_append_tail_kernel, touching `_kpool_decode_update_batched_kernel, kpool_decode_update_and_maybe_write_cache_batched, append_tail_to_topk`.
- Code diff details:
  - `vllm/models/glm5next/amd/sparse_indexer.py` modified +42/-16 (58 lines); hunks: -293,7 +293,20 @@ def sparse_attn_indexer_kpool(; -431,26 +444,25 @@ def sparse_attn_indexer_kpool(; symbols: sparse_attn_indexer_kpool
  - `vllm/models/glm5next/amd/ops/kpool_compress.py` modified +31/-8 (39 lines); hunks: -532,7 +532,7 @@ def _kpool_decode_update_batched_kernel(; -721,7 +721,8 @@ def kpool_decode_update_and_maybe_write_cache_batched(; symbols: _kpool_decode_update_batched_kernel, kpool_decode_update_and_maybe_write_cache_batched, append_tail_to_topk, _expand_pools_and_append_tail_kernel
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/amd/sparse_indexer.py
@@ -293,7 +293,20 @@ def sparse_attn_indexer_kpool(
-    topk_indices_buffer[: hidden_states.shape[0]] = -1
+    # The decode paths below write their rows full-width (tail -1 included),
+    # so only the rows after them need the -1 fill. Every decode return taken
+    # while this is True must keep writing full width (marked below), or the
+    # previous step's indices survive in the tail columns.
+    decode_rows_self_filled = (
diff -- vllm/models/glm5next/amd/ops/kpool_compress.py
@@ -532,7 +532,7 @@ def _kpool_decode_update_batched_kernel(
-    positions_ptr,  # [B, NEXT_N] int32
+    positions_ptr,  # [B, NEXT_N] int32 or int64
@@ -721,7 +721,8 @@ def kpool_decode_update_and_maybe_write_cache_batched(
-        positions: `[num_requests, next_n]` int32.
+        positions: `[num_requests, next_n]` int32 or int64 (pass the
+            model's int64 positions directly; no narrowing copy needed).
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/amd/sparse_indexer.py` modified +42/-16; `vllm/models/glm5next/amd/ops/kpool_compress.py` modified +31/-8
- Risk and verification: Runtime changes concentrate in `vllm/models/glm5next/amd/sparse_indexer.py`, `vllm/models/glm5next/amd/ops/kpool_compress.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #56327 - [LoRA][Model] Add LoRA support for GLM-5.3-Flash

- Link: https://github.com/vllm-project/vllm/pull/56327
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/glm5next/test_kda_conv_weight_refit.py`, `vllm/models/glm5next/common/attention.py`, `vllm/models/glm5next/common/model.py`; associated commits `4c1ddc6d9f38`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +561/-45, 931 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/common/model.py` modified +47/-11 (58 lines); hunks: -80,6 +80,7; -1155,6 +1156,10 @@ def load_weights(self, weights: Iterable[tuple[str, torch...; symbols: load_weights, Glm5NextForConditionalGeneration, touching `load_weights, Glm5NextForConditionalGeneration`; `tests/models/glm5next/test_kda_conv_weight_refit.py` modified +47/-0 (47 lines); hunks: -12,13 +12,17; -50,6 +54,49 @@ def test_fused_conv_loads_checkpoint_shards_in_qkv_order(conv...; symbols: test_fused_conv_loads_checkpoint_shards_in_qkv_order, test_model_refits_lora_wrapped_conv, test_refit_updates_fused_conv_without_moving_it, touching `test_fused_conv_loads_checkpoint_shards_in_qkv_order, test_model_refits_lora_wrapped_conv, test_refit_updates_fused_conv_without_moving_it`; `vllm/models/glm5next/common/attention.py` modified +31/-16 (47 lines); hunks: -21,6 +21,7; -201,6 +202,28 @@ def get_attn_backend(self):; symbols: get_attn_backend, Glm5NextIndexerWkWeightsLinear, process_weights_after_loading, forward, touching `get_attn_backend, Glm5NextIndexerWkWeightsLinear, process_weights_after_loading`; `vllm/model_executor/layers/attention/mla_attention.py` modified +30/-3 (33 lines); hunks: -662,6 +662,8 @@ def __init__(; -1174,6 +1176,8 @@ def forward_impl(; symbols: __init__, forward_impl, prepare_mqa_query, touching `__init__, forward_impl, prepare_mqa_query`.
- Code diff details:
  - `vllm/models/glm5next/common/model.py` modified +47/-11 (58 lines); hunks: -80,6 +80,7; -1155,6 +1156,10 @@ def load_weights(self, weights: Iterable[tuple[str, torch...; symbols: load_weights, Glm5NextForConditionalGeneration
  - `tests/models/glm5next/test_kda_conv_weight_refit.py` modified +47/-0 (47 lines); hunks: -12,13 +12,17; -50,6 +54,49 @@ def test_fused_conv_loads_checkpoint_shards_in_qkv_order(conv...; symbols: test_fused_conv_loads_checkpoint_shards_in_qkv_order, test_model_refits_lora_wrapped_conv, test_refit_updates_fused_conv_without_moving_it
  - `vllm/models/glm5next/common/attention.py` modified +31/-16 (47 lines); hunks: -21,6 +21,7; -201,6 +202,28 @@ def get_attn_backend(self):; symbols: get_attn_backend, Glm5NextIndexerWkWeightsLinear, process_weights_after_loading, forward
  - `vllm/model_executor/layers/attention/mla_attention.py` modified +30/-3 (33 lines); hunks: -662,6 +662,8 @@ def __init__(; -1174,6 +1176,8 @@ def forward_impl(; symbols: __init__, forward_impl, prepare_mqa_query
  - `vllm/models/deepseek_v32/nvidia/model.py` modified +4/-0 (4 lines); hunks: -457,6 +457,10 @@ class DeepseekV32ForCausalLM(DeepseekV2ForCausalLM):; symbols: DeepseekV32ForCausalLM, __init__
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/common/model.py
@@ -80,6 +80,7 @@
+from vllm.model_executor.models.module_mapping import MultiModelKeys
@@ -1155,6 +1156,10 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
+                if name_mapped not in params_dict:
+                    wrapped = _lora_base_layer_name(name_mapped)
+                    if wrapped in params_dict:
+                        name_mapped = wrapped
diff -- tests/models/glm5next/test_kda_conv_weight_refit.py
@@ -12,13 +12,17 @@
+from transformers import Glm5NextConfig, Glm5NextTextConfig
+from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
+from vllm.lora.layers import ColumnParallelLinearWithLoRA
+from vllm.models.glm5next.common.model import Glm5NextModel
@@ -50,6 +54,49 @@ def test_fused_conv_loads_checkpoint_shards_in_qkv_order(conv1d):
+def test_model_refits_lora_wrapped_conv(dist_init, tmp_path):
diff -- vllm/models/glm5next/common/attention.py
@@ -21,6 +21,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/common/model.py` modified +47/-11; `vllm/models/glm5next/common/attention.py` modified +31/-16; `vllm/model_executor/layers/attention/mla_attention.py` modified +30/-3; `vllm/models/deepseek_v32/nvidia/model.py` modified +4/-0
  - tests: `tests/models/glm5next/test_kda_conv_weight_refit.py` modified +47/-0
- Risk and verification: The selected diff files include tests in `tests/models/glm5next/test_kda_conv_weight_refit.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #66812 - [Kernel][Perf] Run GLM-5.3-Flash FP8 routed experts in SM90 DeepGEMM Mega MoE

- Link: https://github.com/vllm-project/vllm/pull/66812
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/zai-org/GLM-5.3-Flash.yaml`, `tests/models/glm5next/test_mega_moe.py`, `vllm/models/glm5next/common/model.py`, `vllm/models/glm5next/nvidia/mega_moe.py`; associated commits `5328ae2fefc4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +447/-83, 972 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/glm5next/test_mega_moe.py` modified +113/-24 (137 lines); hunks: -1,14 +1,19; -19,9 +24,13; symbols: sm100_mega_moe_layout, _block_fp8, utccp, _expected_routed, touching `sm100_mega_moe_layout, _block_fp8, utccp`; `vllm/models/glm5next/nvidia/mega_moe.py` modified +58/-15 (73 lines); hunks: -9,13 +9,16; -28,12 +31,14 @@ class Glm5NextMegaMoEExperts(DeepGemmMegaMoEExperts):; symbols: Glm5NextMegaMoEExperts, __init__, _fusable_shared_experts, shared_weight_loader, touching `Glm5NextMegaMoEExperts, __init__, _fusable_shared_experts`; `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py` modified +42/-14 (56 lines); hunks: -6,7 +6,8; -39,7 +40,7; symbols: MegaMoEWeightSpec, has_global_scale, MegaMoEWeightFormat, uses_nvfp4_api, touching `MegaMoEWeightSpec, has_global_scale, MegaMoEWeightFormat`; `recipes/models/zai-org/GLM-5.3-Flash.yaml` modified +39/-1 (40 lines); hunks: -4,13 +4,14 @@ meta:; -145,6 +146,20 @@ hardware_notes:.
- Code diff details:
  - `tests/models/glm5next/test_mega_moe.py` modified +113/-24 (137 lines); hunks: -1,14 +1,19; -19,9 +24,13; symbols: sm100_mega_moe_layout, _block_fp8, utccp, _expected_routed
  - `vllm/models/glm5next/nvidia/mega_moe.py` modified +58/-15 (73 lines); hunks: -9,13 +9,16; -28,12 +31,14 @@ class Glm5NextMegaMoEExperts(DeepGemmMegaMoEExperts):; symbols: Glm5NextMegaMoEExperts, __init__, _fusable_shared_experts, shared_weight_loader
  - `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py` modified +42/-14 (56 lines); hunks: -6,7 +6,8; -39,7 +40,7; symbols: MegaMoEWeightSpec, has_global_scale, MegaMoEWeightFormat, uses_nvfp4_api
  - `recipes/models/zai-org/GLM-5.3-Flash.yaml` modified +39/-1 (40 lines); hunks: -4,13 +4,14 @@ meta:; -145,6 +146,20 @@ hardware_notes:
  - `vllm/models/glm5next/common/model.py` modified +17/-13 (30 lines); hunks: -32,8 +32,8; -250,6 +250,7 @@ def __init__(; symbols: __init__, _init_mega_moe_experts, finalize_mega_moe_weights
- Key code excerpts:

```diff
diff -- tests/models/glm5next/test_mega_moe.py
@@ -1,14 +1,19 @@
-MegaMoE kernel layout, and BF16 shards loaded as they are."""
+MegaMoE kernel layout (kept as block-FP8 on SM90), and BF16 shards loaded as
+they are."""
-from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import MegaMoEActivation
+from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
+    MEGA_MOE_FP8_BLOCK_SM90,
diff -- vllm/models/glm5next/nvidia/mega_moe.py
@@ -9,13 +9,16 @@
+    MEGA_MOE_FP8_BLOCK_SM90,
+from vllm.platforms import current_platform
+from vllm.utils.deep_gemm import transform_fp8_block_sf_for_sm90_mega_moe
@@ -28,12 +31,14 @@ class Glm5NextMegaMoEExperts(DeepGemmMegaMoEExperts):
-    float32 scale per `weight_block_size` block; the kernel takes power-of-two
-    UE8M0 scales per 1x32. Loading writes each weight shard straight into the
diff -- vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py
@@ -6,7 +6,8 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/glm5next/test_mega_moe.py` modified +113/-24; `tests/kernels/moe/test_deep_gemm_mega_moe.py` modified +126/-0
  - runtime: `vllm/models/glm5next/nvidia/mega_moe.py` modified +58/-15; `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py` modified +42/-14; `vllm/models/glm5next/common/model.py` modified +17/-13
  - docs: `recipes/models/zai-org/GLM-5.3-Flash.yaml` modified +39/-1
- Risk and verification: The selected diff files include tests in `tests/models/glm5next/test_mega_moe.py`, `tests/kernels/moe/test_deep_gemm_mega_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #69001 - [Perf][GLM-5.3-Flash] Enable fused all-reduce + mHC + RMSNorm on Hopper, 8.7%E2E Throughput Improvement

- Link: https://github.com/vllm-project/vllm/pull/69001
- Status/date: merged / 2026-11-23
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/glm5next/test_specialized_decode_ar_mhc.py`, `vllm/models/glm5next/common/mtp.py`, `vllm/models/glm5next/nvidia/specialized_decode/all_reduce_mhc.py`, `vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py`; associated commits `a289c722dd59`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +313/-19, 493 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/glm5next/test_specialized_decode_ar_mhc.py` modified +195/-1 (196 lines); hunks: -25,6 +25,18 @@ def _reference(peers, i):; -131,10 +143,192 @@ def check(outputs, i):; symbols: _reference, check, connected, test_all_reduce_mhc_boundary_matches_reference, touching `_reference, check, connected`; `vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py` modified +47/-11 (58 lines); hunks: -1,7 +1,8; -15,6 +16,9 @@ class DecodeConfig:; symbols: DecodeConfig, specialized_decode_config, unsupported, touching `DecodeConfig, specialized_decode_config, unsupported`; `vllm/models/glm5next/nvidia/specialized_decode/all_reduce_mhc.py` modified +50/-6 (56 lines); hunks: -160,6 +160,7 @@ def __init__(; -179,6 +180,7 @@ def __init__(; symbols: __init__, smem_size_in_bytes, kernel, touching `__init__, smem_size_in_bytes, kernel`; `vllm/models/glm5next/common/mtp.py` modified +4/-1 (5 lines); hunks: -152,7 +152,10 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, _specialized_draft, touching `__init__, _specialized_draft`.
- Code diff details:
  - `tests/models/glm5next/test_specialized_decode_ar_mhc.py` modified +195/-1 (196 lines); hunks: -25,6 +25,18 @@ def _reference(peers, i):; -131,10 +143,192 @@ def check(outputs, i):; symbols: _reference, check, connected, test_all_reduce_mhc_boundary_matches_reference
  - `vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py` modified +47/-11 (58 lines); hunks: -1,7 +1,8; -15,6 +16,9 @@ class DecodeConfig:; symbols: DecodeConfig, specialized_decode_config, unsupported
  - `vllm/models/glm5next/nvidia/specialized_decode/all_reduce_mhc.py` modified +50/-6 (56 lines); hunks: -160,6 +160,7 @@ def __init__(; -179,6 +180,7 @@ def __init__(; symbols: __init__, smem_size_in_bytes, kernel
  - `vllm/models/glm5next/common/mtp.py` modified +4/-1 (5 lines); hunks: -152,7 +152,10 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, _specialized_draft
- Key code excerpts:

```diff
diff -- tests/models/glm5next/test_specialized_decode_ar_mhc.py
@@ -25,6 +25,18 @@ def _reference(peers, i):
+    if current_platform.is_device_capability_family(90):
+        from vllm.model_executor.kernels.mhc.tilelang import (
+            mhc_fused_post_pre_tilelang,
+        )
+        # The deployed TileLang path computes small-batch mix coefficients
+        # from the FP32 post output, and norm variance before BF16 collapse.
diff -- vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py
@@ -1,7 +1,8 @@
-GB300 TP4, enabled by default; `decode_backend=stock` disables it.
+Blackwell TP4 and fused mHC boundaries on Hopper TP4, enabled by default;
+`decode_backend=stock` disables it.
@@ -15,6 +16,9 @@ class DecodeConfig:
+    boundary_only: bool = (
+        False  # TODO(wentao): refactor this after fully support in hopper
diff -- vllm/models/glm5next/nvidia/specialized_decode/all_reduce_mhc.py
@@ -160,6 +160,7 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/glm5next/test_specialized_decode_ar_mhc.py` modified +195/-1
  - runtime: `vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py` modified +47/-11; `vllm/models/glm5next/nvidia/specialized_decode/all_reduce_mhc.py` modified +50/-6; `vllm/models/glm5next/common/mtp.py` modified +4/-1
- Risk and verification: The selected diff files include tests in `tests/models/glm5next/test_specialized_decode_ar_mhc.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #68922 - [Bugfix][Rust Frontend] glm5_next: render developer messages like the HF renderer

- Link: https://github.com/vllm-project/vllm/pull/68922
- Status/date: merged / 2026-11-24
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/chat/src/renderer/glm5_next/encoding.rs`, `rust/src/chat/src/renderer/glm5_next/tests.rs`; associated commits `f4655507a93f`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 2 files, +207/-4, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/chat/src/renderer/glm5_next/tests.rs` modified +134/-0 (134 lines); `rust/src/chat/src/renderer/glm5_next/encoding.rs` modified +73/-4 (77 lines).
- Code diff details:
  - `rust/src/chat/src/renderer/glm5_next/tests.rs` modified +134/-0 (134 lines)
  - `rust/src/chat/src/renderer/glm5_next/encoding.rs` modified +73/-4 (77 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - other: `rust/src/chat/src/renderer/glm5_next/tests.rs` modified +134/-0; `rust/src/chat/src/renderer/glm5_next/encoding.rs` modified +73/-4
- Risk and verification: No explicit test appears among the selected files; future edits should add or run model loading, short generation, and parser/multimodal regression checks.

### PR #66884 - [Perf][GLM-5.3-Flash] KDA: planar short conv for chunked prefill on SM10x

- Link: https://github.com/vllm-project/vllm/pull/66884
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `benchmarks/kernels/benchmark_glm5next_kda_prefill_conv.py`, `recipes/models/zai-org/GLM-5.3-Flash.yaml`, `tests/models/glm5next/test_kda_prefill_conv.py`, `tests/models/glm5next/test_kda_recurrent.py`, `vllm/models/glm5next/common/kda.py` and 6 files; associated commits `a588d3974e08`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +2719/-11, 2798 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/nvidia/ops/kda_prefill_conv.py` added +1212/-0 (1212 lines); hunks: -0,0 +1,1212; symbols: _split_rows, _join_rows, _rows4, _unrows4, touching `_split_rows, _join_rows, _rows4`; `tests/models/glm5next/test_kda_prefill_conv.py` added +1021/-0 (1021 lines); hunks: -0,0 +1,1021; symbols: model_row_pad, _assert_within_one_ulp, _run, states, touching `model_row_pad, _assert_within_one_ulp, _run`; `vllm/models/glm5next/common/kda.py` modified +163/-10 (173 lines); hunks: -49,6 +49,11; -194,6 +199,61 @@ def _resolve_kda_prefill_backend(; symbols: _resolve_kda_prefill_backend, _resolve_kda_prefill_conv, _fused_qkv_conv1d, Glm5NextLinearAttention, touching `_resolve_kda_prefill_backend, _resolve_kda_prefill_conv, _fused_qkv_conv1d`; `recipes/models/zai-org/GLM-5.3-Flash.yaml` modified +11/-1 (12 lines); hunks: -4,7 +4,7 @@ meta:; -299,6 +299,16 @@ guide: |.
- Code diff details:
  - `vllm/models/glm5next/nvidia/ops/kda_prefill_conv.py` added +1212/-0 (1212 lines); hunks: -0,0 +1,1212; symbols: _split_rows, _join_rows, _rows4, _unrows4
  - `tests/models/glm5next/test_kda_prefill_conv.py` added +1021/-0 (1021 lines); hunks: -0,0 +1,1021; symbols: model_row_pad, _assert_within_one_ulp, _run, states
  - `vllm/models/glm5next/common/kda.py` modified +163/-10 (173 lines); hunks: -49,6 +49,11; -194,6 +199,61 @@ def _resolve_kda_prefill_backend(; symbols: _resolve_kda_prefill_backend, _resolve_kda_prefill_conv, _fused_qkv_conv1d, Glm5NextLinearAttention
  - `recipes/models/zai-org/GLM-5.3-Flash.yaml` modified +11/-1 (12 lines); hunks: -4,7 +4,7 @@ meta:; -299,6 +299,16 @@ guide: |
  - `tests/models/glm5next/test_kda_recurrent.py` modified +1/-0 (1 lines); hunks: -317,6 +317,7 @@ def test_prefill_checkpoint_resumes_suffix(; symbols: test_prefill_checkpoint_resumes_suffix
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/nvidia/ops/kda_prefill_conv.py
@@ -0,0 +1,1212 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Varlen causal short conv + SiLU as a tile stencil, planar output.
+Written for the GLM-5.3-Flash KDA prefill path (`kda_prefill_conv`: the
+default `auto` takes it on SM10x); the kernels are width-4 `causal_conv1d_fn`
+replacements for any caller.
diff -- tests/models/glm5next/test_kda_prefill_conv.py
@@ -0,0 +1,1021 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""GLM-5.3-Flash planar KDA prefill conv (`kda_prefill_conv`: `auto`, the default,
+takes it on SM10x): the kernel, its startup JIT warmup and its wiring in the KDA
+layer.
+Kernel. `causal_conv1d_planar` replaces `causal_conv1d_fn` on the chunked
diff -- vllm/models/glm5next/common/kda.py
@@ -49,6 +49,11 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/nvidia/ops/kda_prefill_conv.py` added +1212/-0; `vllm/models/glm5next/common/kda.py` modified +163/-10
  - tests: `tests/models/glm5next/test_kda_prefill_conv.py` added +1021/-0; `tests/models/glm5next/test_kda_recurrent.py` modified +1/-0
  - docs: `recipes/models/zai-org/GLM-5.3-Flash.yaml` modified +11/-1
  - other: `benchmarks/kernels/benchmark_glm5next_kda_prefill_conv.py` added +311/-0
- Risk and verification: The selected diff files include tests in `tests/models/glm5next/test_kda_prefill_conv.py`, `tests/models/glm5next/test_kda_recurrent.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #70796 - [Rust Frontend] Share one special-token prompt writer between GLM-5 and DeepSeek

- Link: https://github.com/vllm-project/vllm/pull/70796
- Status/date: merged / 2026-12-01
- Trace source: `git log --name-only -- <model-files>` found it through `rust/src/chat/src/renderer/glm5_next/encoding.rs`, `rust/src/chat/src/renderer/glm5_next/mod.rs`, `rust/src/chat/src/renderer/glm5_next/tests.rs`; associated commits `0a04108d59fd`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 12 files, +348/-382, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `rust/src/chat/src/renderer/glm5_next/encoding.rs` modified +68/-38 (106 lines); `rust/src/chat/src/renderer/glm5_next/mod.rs` modified +8/-4 (12 lines); `rust/src/chat/src/renderer/glm5_next/tests.rs` modified +4/-3 (7 lines); `rust/src/chat/src/renderer/deepseek_v41/mod.rs` modified +3/-2 (5 lines).
- Code diff details:
  - `rust/src/chat/src/renderer/glm5_next/encoding.rs` modified +68/-38 (106 lines)
  - `rust/src/chat/src/renderer/glm5_next/mod.rs` modified +8/-4 (12 lines)
  - `rust/src/chat/src/renderer/glm5_next/tests.rs` modified +4/-3 (7 lines)
  - `rust/src/chat/src/renderer/deepseek_v41/mod.rs` modified +3/-2 (5 lines)
  - `rust/src/chat/src/renderer/mod.rs` modified +1/-0 (1 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - other: `rust/src/chat/src/renderer/glm5_next/encoding.rs` modified +68/-38; `rust/src/chat/src/renderer/glm5_next/mod.rs` modified +8/-4; `rust/src/chat/src/renderer/glm5_next/tests.rs` modified +4/-3; `rust/src/chat/src/renderer/deepseek_v41/mod.rs` modified +3/-2; `rust/src/chat/src/renderer/mod.rs` modified +1/-0
- Risk and verification: No explicit test appears among the selected files; future edits should add or run model loading, short generation, and parser/multimodal regression checks.

### PR #70003 - [Perf][GLM-5.3-Flash] Enable full specialized decode on Hopper, 11.8%~12.0% E2E Throughput Improvement

- Link: https://github.com/vllm-project/vllm/pull/70003
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/glm5next/test_specialized_decode_all_reduce_norm.py`, `tests/models/glm5next/test_specialized_decode_ar_mhc.py`, `tests/models/glm5next/test_specialized_decode_dense_mlp.py`, `tests/models/glm5next/test_specialized_decode_dsa_attention.py`, `tests/models/glm5next/test_specialized_decode_indexer.py` and 23 files; associated commits `ad1b88ff18cb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 27 files, +728/-320, 1932 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/glm5next/test_specialized_decode_ar_mhc.py` modified +91/-31 (122 lines); hunks: -6,17 +6,22; -194,31 +199,55 @@ def test_all_reduce_mhc_boundary_matches_reference():; symbols: _reference, test_all_reduce_mhc_boundary_matches_reference, _HopperDummyModelLoader, load_weights, touching `_reference, test_all_reduce_mhc_boundary_matches_reference, _HopperDummyModelLoader`; `vllm/models/glm5next/nvidia/specialized_decode/policy.py` modified +110/-3 (113 lines); hunks: -7,9 +7,7; -63,6 +61,115; symbols: _kda_restrictions, unsupported_platform, _supports_sm90_dsa, platform_policy, touching `_kda_restrictions, unsupported_platform, _supports_sm90_dsa`; `vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py` modified +18/-85 (103 lines); hunks: -1,8 +1,9; -16,9 +17,6 @@ class DecodeConfig:; symbols: DecodeConfig, specialized_decode_config, kda_dtypes, touching `DecodeConfig, specialized_decode_config, kda_dtypes`; `vllm/models/glm5next/nvidia/specialized_decode/triton_moe.py` added +101/-0 (101 lines); hunks: -0,0 +1,101; symbols: build_triton_moe, _build_layer, run, touching `build_triton_moe, _build_layer, run`.
- Code diff details:
  - `tests/models/glm5next/test_specialized_decode_ar_mhc.py` modified +91/-31 (122 lines); hunks: -6,17 +6,22; -194,31 +199,55 @@ def test_all_reduce_mhc_boundary_matches_reference():; symbols: _reference, test_all_reduce_mhc_boundary_matches_reference, _HopperDummyModelLoader, load_weights
  - `vllm/models/glm5next/nvidia/specialized_decode/policy.py` modified +110/-3 (113 lines); hunks: -7,9 +7,7; -63,6 +61,115; symbols: _kda_restrictions, unsupported_platform, _supports_sm90_dsa, platform_policy
  - `vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py` modified +18/-85 (103 lines); hunks: -1,8 +1,9; -16,9 +17,6 @@ class DecodeConfig:; symbols: DecodeConfig, specialized_decode_config, kda_dtypes
  - `vllm/models/glm5next/nvidia/specialized_decode/triton_moe.py` added +101/-0 (101 lines); hunks: -0,0 +1,101; symbols: build_triton_moe, _build_layer, run
  - `vllm/models/glm5next/nvidia/specialized_decode/runtime/decode.py` modified +44/-27 (71 lines); hunks: -99,12 +99,35 @@ class LayerStages:; -179,16 +202,7 @@ def _build_mega(self, prefill_q: int = 1) -> dict[int, Any]:; symbols: LayerStages, _build_moe, _prepare_router, _build_mega
- Key code excerpts:

```diff
diff -- tests/models/glm5next/test_specialized_decode_ar_mhc.py
@@ -6,17 +6,22 @@
-from vllm.distributed.parallel_state import get_tp_group
+from vllm.distributed.parallel_state import get_tensor_model_parallel_rank, get_tp_group
+from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
+from vllm.model_executor.model_loader import register_model_loader
+from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader
+from vllm.model_executor.model_loader.weight_utils import initialize_single_dummy_weight
diff -- vllm/models/glm5next/nvidia/specialized_decode/policy.py
@@ -7,9 +7,7 @@
-from .cutedsl.policy import (
-    batch_table,
-)
+from .cutedsl.policy import batch_table
@@ -63,6 +61,115 @@
+_SM90_OVERRIDES = {
diff -- vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py
@@ -1,8 +1,9 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/glm5next/test_specialized_decode_ar_mhc.py` modified +91/-31; `tests/models/glm5next/test_specialized_decode_dsa_attention.py` modified +21/-12
  - runtime: `vllm/models/glm5next/nvidia/specialized_decode/policy.py` modified +110/-3; `vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py` modified +18/-85; `vllm/models/glm5next/nvidia/specialized_decode/triton_moe.py` added +101/-0; `vllm/models/glm5next/nvidia/specialized_decode/runtime/decode.py` modified +44/-27; `vllm/models/glm5next/nvidia/specialized_decode/dsa_attention.py` modified +40/-20; `vllm/model_executor/layers/fused_moe/experts/triton_moe.py` modified +19/-12
- Risk and verification: The selected diff files include tests in `tests/models/glm5next/test_specialized_decode_ar_mhc.py`, `tests/models/glm5next/test_specialized_decode_dsa_attention.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #72496 - [GLM 5.3 Flash Perf] Support hopper tp8 latency specialized kernel, 30% E2E Throughput Improvement

- Link: https://github.com/vllm-project/vllm/pull/72496
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/glm5next/test_specialized_decode_ar_mhc.py`, `vllm/models/glm5next/nvidia/specialized_decode/all_reduce_mhc.py`, `vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py`; associated commits `61d671c25690`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +66/-33, 205 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/nvidia/specialized_decode/all_reduce_mhc.py` modified +60/-30 (90 lines); hunks: -7,7 +7,7; -162,13 +162,15 @@ def __init__(; symbols: __init__, _block_reduce_to_cluster, _load_partials, _reset_partials, touching `__init__, _block_reduce_to_cluster, _load_partials`; `tests/models/glm5next/test_specialized_decode_ar_mhc.py` modified +3/-2 (5 lines); hunks: -275,7 +275,8 @@ def hopper_model_config(tmp_path):; -292,7 +293,7 @@ def test_hopper_default_dispatch(hopper_model_config, mode):; symbols: hopper_model_config, test_hopper_default_dispatch, touching `hopper_model_config, test_hopper_default_dispatch`; `vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py` modified +3/-1 (4 lines); hunks: -87,6 +87,7 @@ def _unsupported_deployment(vllm_config) -> list[str]:; -100,6 +101,7 @@ def _unsupported_deployment(vllm_config) -> list[str]:; symbols: _unsupported_deployment, touching `_unsupported_deployment`.
- Code diff details:
  - `vllm/models/glm5next/nvidia/specialized_decode/all_reduce_mhc.py` modified +60/-30 (90 lines); hunks: -7,7 +7,7; -162,13 +162,15 @@ def __init__(; symbols: __init__, _block_reduce_to_cluster, _load_partials, _reset_partials
  - `tests/models/glm5next/test_specialized_decode_ar_mhc.py` modified +3/-2 (5 lines); hunks: -275,7 +275,8 @@ def hopper_model_config(tmp_path):; -292,7 +293,7 @@ def test_hopper_default_dispatch(hopper_model_config, mode):; symbols: hopper_model_config, test_hopper_default_dispatch
  - `vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py` modified +3/-1 (4 lines); hunks: -87,6 +87,7 @@ def _unsupported_deployment(vllm_config) -> list[str]:; -100,6 +101,7 @@ def _unsupported_deployment(vllm_config) -> list[str]:; symbols: _unsupported_deployment
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/nvidia/specialized_decode/all_reduce_mhc.py
@@ -7,7 +7,7 @@
-   four-lane group reads rank `r`) and sums them,
+   four-lane group reads ranks `r, r + 4, ...`) and sums them,
@@ -162,13 +162,15 @@ def __init__(
-        if tp != HC:
-            raise ValueError("one rank lane per hc stream: tp must be 4")
+        if tp not in (HC, 2 * HC):
diff -- tests/models/glm5next/test_specialized_decode_ar_mhc.py
@@ -275,7 +275,8 @@ def hopper_model_config(tmp_path):
-def test_hopper_default_dispatch(hopper_model_config, mode):
+@pytest.mark.parametrize("tp", [4, 8])
+def test_hopper_default_dispatch(hopper_model_config, mode, tp):
@@ -292,7 +293,7 @@ def test_hopper_default_dispatch(hopper_model_config, mode):
-        tensor_parallel_size=4,
+        tensor_parallel_size=tp,
diff -- vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py
@@ -87,6 +87,7 @@ def _unsupported_deployment(vllm_config) -> list[str]:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/nvidia/specialized_decode/all_reduce_mhc.py` modified +60/-30; `vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py` modified +3/-1
  - tests: `tests/models/glm5next/test_specialized_decode_ar_mhc.py` modified +3/-2
- Risk and verification: The selected diff files include tests in `tests/models/glm5next/test_specialized_decode_ar_mhc.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #73101 - [Perf][GLM-5.3-Flash] Use grouped CuTeDSL MoE for Hopper specialized decode, 4.2% E2E Throughput Improvement

- Link: https://github.com/vllm-project/vllm/pull/73101
- Status/date: merged / 2026-12-12
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/glm5next/test_specialized_decode_ar_mhc.py`, `vllm/models/glm5next/nvidia/specialized_decode/cutedsl/hopper_grouped_moe.py`, `vllm/models/glm5next/nvidia/specialized_decode/cutedsl/host.py`, `vllm/models/glm5next/nvidia/specialized_decode/grouped_moe.py`, `vllm/models/glm5next/nvidia/specialized_decode/moe.py` and 8 files; associated commits `192e23a6ce8e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +705/-143, 994 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/glm5next/nvidia/specialized_decode/cutedsl/hopper_grouped_moe.py` added +522/-0 (522 lines); hunks: -0,0 +1,522; symbols: _load_weight, _stage_weights, _quantize_row, _GroupedMoe, touching `_load_weight, _stage_weights, _quantize_row`; `vllm/models/glm5next/nvidia/specialized_decode/moe.py` added +115/-0 (115 lines); hunks: -0,0 +1,115; symbols: build_moe, _weights_supported, _build_layer, run, touching `build_moe, _weights_supported, _build_layer`; `vllm/models/glm5next/nvidia/specialized_decode/triton_moe.py` removed +0/-101 (101 lines); hunks: -1,101 +0,0; symbols: build_triton_moe, _build_layer, run, touching `build_triton_moe, _build_layer, run`; `vllm/models/glm5next/nvidia/specialized_decode/runtime/decode.py` modified +16/-11 (27 lines); hunks: -106,14 +106,16 @@ class LayerStages:; -336,11 +338,14 @@ def mlp(self, layer, x, moe_policy_tokens: int | None = No...; symbols: LayerStages, _build_moe, _prepare_router, mlp, touching `LayerStages, _build_moe, _prepare_router`.
- Code diff details:
  - `vllm/models/glm5next/nvidia/specialized_decode/cutedsl/hopper_grouped_moe.py` added +522/-0 (522 lines); hunks: -0,0 +1,522; symbols: _load_weight, _stage_weights, _quantize_row, _GroupedMoe
  - `vllm/models/glm5next/nvidia/specialized_decode/moe.py` added +115/-0 (115 lines); hunks: -0,0 +1,115; symbols: build_moe, _weights_supported, _build_layer, run
  - `vllm/models/glm5next/nvidia/specialized_decode/triton_moe.py` removed +0/-101 (101 lines); hunks: -1,101 +0,0; symbols: build_triton_moe, _build_layer, run
  - `vllm/models/glm5next/nvidia/specialized_decode/runtime/decode.py` modified +16/-11 (27 lines); hunks: -106,14 +106,16 @@ class LayerStages:; -336,11 +338,14 @@ def mlp(self, layer, x, moe_policy_tokens: int | None = No...; symbols: LayerStages, _build_moe, _prepare_router, mlp
  - `tests/models/glm5next/test_specialized_decode_ar_mhc.py` modified +15/-3 (18 lines); hunks: -273,7 +273,15 @@ def hopper_model_config(tmp_path):; -289,7 +297,9 @@ def test_hopper_default_dispatch(hopper_model_config, mode,...; symbols: hopper_model_config, test_hopper_default_dispatch
- Key code excerpts:

```diff
diff -- vllm/models/glm5next/nvidia/specialized_decode/cutedsl/hopper_grouped_moe.py
@@ -0,0 +1,522 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""SM90 block-FP8 expert groups, including the shared expert."""
+from functools import cache
+import cuda.bindings.driver as cuda
+import cutlass
diff -- vllm/models/glm5next/nvidia/specialized_decode/moe.py
@@ -0,0 +1,115 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Block-FP8 MoE stages with finalize fused into the decode boundary."""
+import torch
+from vllm.logger import init_logger
+from vllm.model_executor.layers.fused_moe.activation import MoEActivation
diff -- vllm/models/glm5next/nvidia/specialized_decode/triton_moe.py
@@ -1,101 +0,0 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/glm5next/nvidia/specialized_decode/cutedsl/hopper_grouped_moe.py` added +522/-0; `vllm/models/glm5next/nvidia/specialized_decode/moe.py` added +115/-0; `vllm/models/glm5next/nvidia/specialized_decode/triton_moe.py` removed +0/-101; `vllm/models/glm5next/nvidia/specialized_decode/runtime/decode.py` modified +16/-11; `vllm/models/glm5next/nvidia/specialized_decode/cutedsl/host.py` modified +10/-4; `vllm/models/glm5next/nvidia/specialized_decode/policy.py` modified +8/-5
  - tests: `tests/models/glm5next/test_specialized_decode_ar_mhc.py` modified +15/-3
- Risk and verification: The selected diff files include tests in `tests/models/glm5next/test_specialized_decode_ar_mhc.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #74011 - [Recipe] Add Hygon BW1100 DCU support for GLM-5.3

- Link: https://github.com/vllm-project/vllm/pull/74011
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/zai-org/GLM-5.3.yaml`; associated commits `a26e9c772ade`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +70/-2, 151 patch lines available.

- `recipes/models/zai-org/GLM-5.3.yaml` modified +70/-2 (72 lines); hunks: -4,7 +4,7 @@ meta:; -23,6 +23,8 @@ meta:

```diff
diff -- recipes/models/zai-org/GLM-5.3.yaml
@@ -4,7 +4,7 @@ meta:
-  date_updated: 2026-10-19
+  date_updated: 2026-12-13
@@ -23,6 +23,8 @@ meta:
+    # FP8 + 2-token MTP validated 2026-12-13 on 8× Hygon BW1100 HCU/DCU (TP8).
+    bw1100_8x: verified
@@ -62,13 +64,18 @@ features:
```

### PR #66882 - [Model][GLM-5.3] Load ModelOpt mixed-precision checkpoints into BF16 attention and vision

- Link: https://github.com/vllm-project/vllm/pull/66882
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/glm5next/test_modelopt_dequant.py`, `vllm/models/glm5next/common/model.py`, `vllm/models/glm5next/common/modelopt_dequant.py`, `vllm/models/glm5next/common/mtp.py`, `vllm/models/glm5next/common/multimodal.py`; associated commits `93036401f68a`
- Generated inventory (not a manual audit): GitHub files API, 7 files, +500/-13, 617 patch lines available.

- `vllm/models/glm5next/common/modelopt_dequant.py` added +229/-0 (229 lines); hunks: -0,0 +1,229; symbols: is_modelopt_mixed, _split, _is_quantized_weight, _block_scale
- `tests/models/glm5next/test_modelopt_dequant.py` added +158/-0 (158 lines); hunks: -0,0 +1,158; symbols: _fp8, test_mxfp8_matches_reference, test_mxfp8_rejects_nan_scale, test_fp8_block_with_partial_last_block
- `vllm/models/glm5next/common/mtp.py` modified +40/-13 (53 lines); hunks: -45,6 +45,11; -254,6 +259,11 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, load_weights, mtp_weights, process_weights_after_loading
- `vllm/models/glm5next/common/model.py` modified +23/-0 (23 lines); hunks: -106,6 +106,11; -888,6 +893,12 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, forward, process_weights_after_loading, split_mhc_fns
- `vllm/models/glm5next/common/multimodal.py` modified +15/-0 (15 lines); hunks: -57,6 +57,8; -368,8 +370,15 @@ def __init__(; symbols: Glm5NextVisionPatchEmbed, __init__, forward, load_weights

```diff
diff -- vllm/models/glm5next/common/modelopt_dequant.py
@@ -0,0 +1,229 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Load ModelOpt MIXED_PRECISION GLM-5.3 checkpoints into BF16-built modules.
+GLM-5.3-Flash builds its attention (KDA, MLA, the MTP layer's MLA and
+indexer) and its vision tower in BF16. ModelOpt mixed-precision checkpoints
+such as `nvidia/GLM-5.3-Flash-FP4-Local` quantize those modules (MXFP8,
diff -- tests/models/glm5next/test_modelopt_dequant.py
@@ -0,0 +1,158 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Loading ModelOpt mixed-precision weights into BF16 modules. Dequantization
+runs on the current GPU when there is one, so results are compared on the
+CPU."""
+from typing import Any
diff -- vllm/models/glm5next/common/mtp.py
@@ -45,6 +45,11 @@
```

### PR #74551 - [Bugfix][Multimodal] Fix GLM-5.3 incorrect video token budgets for encoder cache profiling

- Link: https://github.com/vllm-project/vllm/pull/74551
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_glm5next.py`, `vllm/models/glm5next/common/multimodal.py`; associated commits `a1683c88cb8e`
- Generated inventory (not a manual audit): GitHub files API, 3 files, +120/-22, 211 patch lines available.

- `tests/models/multimodal/processing/test_glm5next.py` modified +75/-3 (78 lines); hunks: -119,7 +119,7 @@ def test_rust_engine_encoder_profile_builds_dummies(monkeypa...; -136,7 +136,7 @@ def test_image_encoder_cache_covers_full_token_budget():; symbols: test_rust_engine_encoder_profile_builds_dummies, _image_info, _glm5next_info, test_image_encoder_cache_covers_full_token_budget
- `vllm/models/glm5next/common/multimodal.py` modified +32/-10 (42 lines); hunks: -5,6 +5,7; -645,30 +646,51 @@ def _pixels_per_token(cls, proc) -> int:; symbols: _pixels_per_token, _processor_pixel_budget, _get_image_max_pixels, _get_video_max_pixels

```diff
diff -- tests/models/multimodal/processing/test_glm5next.py
@@ -119,7 +119,7 @@ def test_rust_engine_encoder_profile_builds_dummies(monkeypatch, modality):
-def _image_info(**kwargs):
+def _glm5next_info(**kwargs):
@@ -136,7 +136,7 @@ def test_image_encoder_cache_covers_full_token_budget():
-    info = _image_info()
+    info = _glm5next_info()
@@ -158,10 +158,82 @@ def test_image_encoder_cache_covers_full_token_budget():
diff -- vllm/models/glm5next/common/multimodal.py
@@ -5,6 +5,7 @@
+from typing import Any
@@ -645,30 +646,51 @@ def _pixels_per_token(cls, proc) -> int:
-    def _processor_pixel_budget(self, proc) -> tuple[int, int]:
+    def _processor_pixel_budget(
+        self, proc, mm_kwargs: Mapping[str, Any]
+    ) -> tuple[int, int]:
```

### PR #68855 - [fix] fix GLM5Next KV-scale name remapping for checkpoint compatibility

- Link: https://github.com/vllm-project/vllm/pull/68855
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/common/model.py`; associated commits `5a6706eb7264`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +23/-1, 38 patch lines available.

- `vllm/models/glm5next/common/model.py` modified +23/-1 (24 lines); hunks: -1225,7 +1225,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; -1642,6 +1642,28 @@ def _fused_shared_expert_name(name: str, n_routed_experts...; symbols: load_weights, _fused_shared_expert_name, _remap_glm5next_kv_scale_name, _find_unique_weight_name

```diff
diff -- vllm/models/glm5next/common/model.py
@@ -1225,7 +1225,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
-                    remapped_name = maybe_remap_kv_scale_name(name, params_dict)
+                    remapped_name = _remap_glm5next_kv_scale_name(name, params_dict)
@@ -1642,6 +1642,28 @@ def _fused_shared_expert_name(name: str, n_routed_experts: int) -> str:
+def _remap_glm5next_kv_scale_name(name: str, params_dict: dict) -> str | None:
+    """Map GLM5Next checkpoint cache scales to its nested MLA parameters.
+    GLM checkpoints use `self_attn.attn` (or bare `self_attn`) scale
```

### PR #74799 - [Perf][GLM-5.3] Enable specialized decode on Hopper, 15.3% E2E Throughput Improvement

- Link: https://github.com/vllm-project/vllm/pull/74799
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/deepseek_v32/test_glm53_decode_kernels.py`, `vllm/models/deepseek_v32/nvidia/glm53_decode/__init__.py`, `vllm/models/deepseek_v32/nvidia/glm53_decode/all_reduce_norm.py`, `vllm/models/deepseek_v32/nvidia/glm53_decode/attention.py`, `vllm/models/deepseek_v32/nvidia/glm53_decode/fp8.py` and 8 files; associated commits `955e8a33cfa8`
- Generated inventory (not a manual audit): GitHub files API, 13 files, +1618/-22, 1760 patch lines available.

- `vllm/models/deepseek_v32/nvidia/glm53_decode/fp8.py` added +440/-0 (440 lines); hunks: -0,0 +1,440; symbols: _MmaGemv, __init__, __call__, _row
- `vllm/models/deepseek_v32/nvidia/glm53_decode/__init__.py` added +432/-0 (432 lines); hunks: -0,0 +1,432; symbols: use_glm53_specialized_decode, _build_mlp, _dense_forward, _build_moe
- `vllm/models/deepseek_v32/nvidia/glm53_decode/attention.py` added +230/-0 (230 lines); hunks: -0,0 +1,230; symbols: Glm53DsaDecode, __init__, _project, __call__
- `vllm/models/deepseek_v32/nvidia/glm53_decode/all_reduce_norm.py` added +205/-0 (205 lines); hunks: -0,0 +1,205; symbols: _RouteMajorPublish, __init__, __call__, kernel
- `vllm/models/deepseek_v32/nvidia/glm53_decode/moe.py` added +134/-0 (134 lines); hunks: -0,0 +1,134; symbols: RouteMajorMoEOutput, RouteMajorExperts, __init__, __call__
- `tests/models/deepseek_v32/test_glm53_decode_kernels.py` added +126/-0 (126 lines); hunks: -0,0 +1,126; symbols: test_absorb_query_with_rope_stride, test_value_gemv_replays_with_reloaded_weights, test_fp8_projection_with_256_input_width, _check_route_major_norm
- `vllm/models/glm5next/nvidia/specialized_decode/dsa_attention.py` modified +14/-17 (31 lines); hunks: -188,16 +188,14 @@ class _HeadGemvKernel:; -235,7 +233,7 @@ def kernel(; symbols: _HeadGemvKernel, __init__, kernel, gemv
- `vllm/models/deepseek_v32/nvidia/glm53_decode/gemv.py` added +12/-0 (12 lines); hunks: -0,0 +1,12; symbols: absorb_query

```diff
diff -- vllm/models/deepseek_v32/nvidia/glm53_decode/fp8.py
@@ -0,0 +1,440 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""GLM-5.3 small-batch block-FP8 projections and SwiGLU MLP.
+The MMA implementation is adapted from the GLM-5.3 Flash dense MLP.
+"""
+import cuda.bindings.driver as cuda
diff -- vllm/models/deepseek_v32/nvidia/glm53_decode/__init__.py
@@ -0,0 +1,432 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""GLM's CUDA DSA entry point and GLM-5.3 specialized decode."""
+from functools import partial
+import torch
+from vllm import envs
diff -- vllm/models/deepseek_v32/nvidia/glm53_decode/attention.py
@@ -0,0 +1,230 @@
```

### PR #69443 - [GLM 5.3 Flash Perf] TP 8 support for specialized decode kernel on Blackwell, 32.2% E2E Throughput Improvement

- Link: https://github.com/vllm-project/vllm/pull/69443
- Status/date: merged / 2026-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/zai-org/GLM-5.3-Flash.yaml`, `tests/models/glm5next/test_specialized_decode_ar_mhc.py`, `tests/models/glm5next/test_specialized_decode_dense_mlp.py`, `tests/models/glm5next/test_specialized_decode_dsa_attention.py`, `tests/models/glm5next/test_specialized_decode_kda.py` and 15 files; associated commits `561f672f3729`
- Generated inventory (not a manual audit): GitHub files API, 15 files, +124/-65, 554 patch lines available.

- `vllm/models/glm5next/nvidia/specialized_decode/shared_expert.py` modified +22/-19 (41 lines); hunks: -2,7 +2,7; -11,8 +11,8; symbols: _reduce_rows, _store_rows, _DownKernel, __init__
- `vllm/models/glm5next/nvidia/specialized_decode/mega_moe.py` modified +17/-13 (30 lines); hunks: -1,6 +1,6; -51,7 +51,6; symbols: __init__, __call__, kernel
- `tests/models/glm5next/test_specialized_decode_ar_mhc.py` modified +14/-7 (21 lines); hunks: -21,6 +21,7; -268,8 +269,8 @@ def hopper_model_config(tmp_path):; symbols: hopper_model_config, test_hopper_default_dispatch, test_default_dispatch
- `vllm/models/glm5next/nvidia/specialized_decode/kda_split.py` modified +13/-2 (15 lines); hunks: -1,7 +1,7; -14,6 +14,8; symbols: output_position, executable
- `recipes/models/zai-org/GLM-5.3-Flash.yaml` modified +7/-7 (14 lines); hunks: -158,9 +158,9 @@ hardware_notes:; -256,13 +256,13 @@ guide: |
- `vllm/models/glm5next/nvidia/specialized_decode/dense_mlp.py` modified +7/-6 (13 lines); hunks: -80,7 +80,7 @@ def __init__(; -244,10 +244,12 @@ def kernel(self, w: cute.Tensor, s: cute.Tensor, x: cute.T...; symbols: __init__, kernel, _summed, supports
- `tests/models/glm5next/test_specialized_decode_shared_expert.py` modified +7/-5 (12 lines); hunks: -9,7 +9,7; -41,20 +41,22 @@ def _weight(g, n, k):; symbols: _weight, _packed, test_shared_expert_matches_reference
- `vllm/models/glm5next/nvidia/specialized_decode/gemm.py` modified +11/-0 (11 lines); hunks: -29,6 +29,13; -54,6 +61,10

```diff
diff -- vllm/models/glm5next/nvidia/specialized_decode/shared_expert.py
@@ -2,7 +2,7 @@
-The mega kernel's 16-CTA clusters take most of every GPC's SMs, and DeepGEMM's
+The mega kernel's clusters take most of every GPC's SMs, and DeepGEMM's
@@ -11,8 +11,8 @@
-CTA quantizes the activations once into shared memory, and lane l takes 16-byte
-chunk l of every 512 bytes of a row. Products run as mixed-precision FMAs: FP8
+CTA quantizes the activations once into shared memory, and each warp splits
diff -- vllm/models/glm5next/nvidia/specialized_decode/mega_moe.py
@@ -1,6 +1,6 @@
-"""Routed experts of a few decode tokens as one kernel, one 16-CTA cluster per
+"""Routed experts of a few decode tokens as one kernel, one cluster per
@@ -51,7 +51,6 @@
-CLUSTER = 16
@@ -117,10 +116,12 @@ def __init__(
-        assert self.tiles1 * 2 == CLUSTER and self.nk1 // 2 == COLUMNS
diff -- tests/models/glm5next/test_specialized_decode_ar_mhc.py
@@ -21,6 +21,7 @@
```

### PR #64504 - [Perf][GLM-5.3] Extend GLM low-latency BF16 GEMM table on SM103

- Link: https://github.com/vllm-project/vllm/pull/64504
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py`; associated commits `81668ca6e597`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +75/-4, 106 patch lines available.

- `vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py` modified +74/-3 (77 lines); hunks: -5,9 +5,9; -94,12 +94,83 @@ def build_plan(self) -> dict[int, ResolvedCall]:; symbols: build_plan

```diff
diff -- vllm/models/deepseek_v32/nvidia/glm52_low_latency_gemm.py
@@ -5,9 +5,9 @@
-`GLM52_PROJECTIONS_SM100` on B200 (SM100). The SM107 table also covers
-the TP4 projections (q_b, o_proj, shared expert) and the replicated indexer
-projections, which run as BF16 GEMMs at decode batch sizes.
+`GLM52_PROJECTIONS_SM100` on B200 (SM100). The SM103 and SM107 tables also
+cover the TP4 projections (q_b, o_proj, shared expert) and the replicated
+indexer projections, which run as BF16 GEMMs at decode batch sizes.
```

### PR #75046 - [Recipe][ROCm] ShardQ on GLM-5.3

- Link: https://github.com/vllm-project/vllm/pull/75046
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/zai-org/GLM-5.3.yaml`; associated commits `7e61686b0580`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +10/-1, 32 patch lines available.

- `recipes/models/zai-org/GLM-5.3.yaml` modified +10/-1 (11 lines); hunks: -4,7 +4,7 @@ meta:; -260,6 +260,10 @@ hardware_overrides:

```diff
diff -- recipes/models/zai-org/GLM-5.3.yaml
@@ -4,7 +4,7 @@ meta:
-  date_updated: 2026-12-13
+  date_updated: 2026-12-16
@@ -260,6 +260,10 @@ hardware_overrides:
+  mi350x: &gfx950_sparse_mla
+    extra_env:
+      VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA: "1"
```

### PR #76688 - [Recipe] GLM-5.3: add Hygon Channel INT4 W4A8 on BW1100 (DTK 26.10)

- Link: https://github.com/vllm-project/vllm/pull/76688
- Status/date: merged / 2026-12-22
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/zai-org/GLM-5.3.yaml`; associated commits `1a2f2d9246a8`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +123/-0, 157 patch lines available.

- `recipes/models/zai-org/GLM-5.3.yaml` modified +123/-0 (123 lines); hunks: -24,6 +24,8 @@ meta:; -223,6 +225,57 @@ variants:

```diff
diff -- recipes/models/zai-org/GLM-5.3.yaml
@@ -24,6 +24,8 @@ meta:
+    # Channel INT4 W4A8 + 3-token MTP validated 2026-12-22 on the same node
+    # (TP8 + EP, DTK 26.10 / vLLM 0.28.1).
@@ -223,6 +225,57 @@ variants:
+  channel_int4_w4a8:
+    model_id: "hygon/GLM-5.3-Channel-INT4-w4a8"
+    hub: modelscope
```

### PR #77221 - [Recipes] Add GLM-5.4 (MXFP8) for Blackwell and AMD Instinct MI350X / MI355X

- Link: https://github.com/vllm-project/vllm/pull/77221
- Status/date: merged / 2026-12-23
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/zai-org/GLM-5.4.yaml`; associated commits `65e3fb3084bb`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +351/-0, 352 patch lines available.

- `recipes/models/zai-org/GLM-5.4.yaml` added +351/-0 (351 lines); hunks: -0,0 +1,351

```diff
diff -- recipes/models/zai-org/GLM-5.4.yaml
@@ -0,0 +1,351 @@
+# yaml-language-server: $schema=https://recipes.vllm.ai/recipe.schema.json
+meta:
+  title: "GLM-5.4"
+  slug: "glm-5.4"
+  provider: "GLM (Z-AI)"
+  description: "GLM-5.4: a GLM-5 series MoE with a looped middle block (26 prelude, 28 looped twice, 24 coda layers), DSA sparse attention, a vision encoder and an MTP head; MXFP8
```

### PR #77384 - [Recipe] GLM-5.4: add MXFP4-FP8 and INT8 on Zhenwu M890 and 810E

- Link: https://github.com/vllm-project/vllm/pull/77384
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/zai-org/GLM-5.4.yaml`; associated commits `9d797df783ed`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +193/-2, 266 patch lines available.

- `recipes/models/zai-org/GLM-5.4.yaml` modified +193/-2 (195 lines); hunks: -6,15 +6,20 @@ meta:; -47,6 +52,9 @@ features:

```diff
diff -- recipes/models/zai-org/GLM-5.4.yaml
@@ -6,15 +6,20 @@ meta:
-  date_updated: 2026-12-23
+  date_updated: 2026-12-24
+  default_variant:
+    m890: mxfp4
+    810e: int8
+    m890: supported
```

### PR #77418 - [Recipe] GLM-5.4: add GB200 (two trays, TP8)

- Link: https://github.com/vllm-project/vllm/pull/77418
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/zai-org/GLM-5.4.yaml`; associated commits `0fc44d360bcc`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +31/-3, 76 patch lines available.

- `recipes/models/zai-org/GLM-5.4.yaml` modified +31/-3 (34 lines); hunks: -17,6 +17,7 @@ meta:; -66,6 +67,14 @@ features:

```diff
diff -- recipes/models/zai-org/GLM-5.4.yaml
@@ -17,6 +17,7 @@ meta:
+    gb200: verified
@@ -66,6 +67,14 @@ features:
+          # Two GB200 trays run out of memory for the KV cache with MTP at the
+          # default --max-num-seqs (CUDA graphs alone take 41 GiB per GPU).
+          gb200:
+            args:
```

### PR #77499 - [Recipe] GLM-5.4: add H200, FP8 default on Hopper, NVFP4 on Blackwell

- Link: https://github.com/vllm-project/vllm/pull/77499
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/zai-org/GLM-5.4.yaml`; associated commits `97a48ea28b24`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +132/-13, 220 patch lines available.

- `recipes/models/zai-org/GLM-5.4.yaml` modified +132/-13 (145 lines); hunks: -12,12 +12,15 @@ meta:; -87,16 +90,24 @@ features:

```diff
diff -- recipes/models/zai-org/GLM-5.4.yaml
@@ -12,12 +12,15 @@ meta:
+  # Hopper has no native MXFP8 kernels; serve the block-FP8 checkpoint there.
+    hopper: fp8
+    h200: verified
@@ -87,16 +90,24 @@ features:
-        variants: [default]
-        description: "External DFlash2 drafter (Inferact/GLM-5.4-DFlash2-NVFP4) with 5 draft tokens, replicated on every TP rank. Drafts are sampled and verified with lossless blo
```

### PR #76881 - [Perf][GLM-5.3-Flash] Avoid materializing K-pool prefill windows on NVIDIA

- Link: https://github.com/vllm-project/vllm/pull/76881
- Status/date: merged / 2026-12-25
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/nvidia/ops/kpool_compress.py`, `vllm/models/glm5next/nvidia/sparse_indexer.py`; associated commits `91ca40e5aa9b`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +13/-14, 46 patch lines available.

- `vllm/models/glm5next/nvidia/sparse_indexer.py` modified +8/-12 (20 lines); hunks: -89,23 +89,19 @@ def _kpool_compress_insert(; symbols: _kpool_compress_insert
- `vllm/models/glm5next/nvidia/ops/kpool_compress.py` modified +5/-2 (7 lines); hunks: -307,8 +307,11 @@ def kpool_compress_and_write_cache(; symbols: kpool_compress_and_write_cache

```diff
diff -- vllm/models/glm5next/nvidia/sparse_indexer.py
@@ -89,23 +89,19 @@ def _kpool_compress_insert(
-    # No pool can complete in a batch smaller than one pool; also keeps the
-    # clamped gather indices below in bounds.
+    # No pool can complete in a batch smaller than one pool.
-    pos = torch.arange(n, device=k.device)
-    valid = slot_mapping >= 0
-    # Drop pools whose start falls before the batch (leading padding); their
diff -- vllm/models/glm5next/nvidia/ops/kpool_compress.py
@@ -307,8 +307,11 @@ def kpool_compress_and_write_cache(
-    slot_k = slot_k.contiguous()
-    slot_score = slot_score.contiguous()
+    # Row and slot strides are explicit kernel arguments.
+    if slot_k.stride(-1) != 1:
+        slot_k = slot_k.contiguous()
+    if slot_score.stride(-1) != 1:
```

### PR #76117 - [Bugfix][ROCm][GLM-5.3-Flash] Keep the FNUZ NaN byte out of the indexer query on gfx942

- Link: https://github.com/vllm-project/vllm/pull/76117
- Status/date: merged / 2026-12-25
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/glm5next/amd/ops/kpool_compress.py`, `vllm/models/glm5next/common/attention.py`; associated commits `4a12e106525f`
- Generated inventory (not a manual audit): GitHub files API, 3 files, +153/-1, 186 patch lines available.

- `vllm/models/glm5next/amd/ops/kpool_compress.py` modified +100/-0 (100 lines); hunks: -16,6 +16,9; -73,6 +76,103 @@ def _hadamard128(x):; symbols: _hadamard128, _fwht_stage, _fwht_quant_kernel, fwht128_quant_fp8
- `vllm/models/glm5next/common/attention.py` modified +5/-1 (6 lines); hunks: -38,7 +38,6; -50,6 +49,11

```diff
diff -- vllm/models/glm5next/amd/ops/kpool_compress.py
@@ -16,6 +16,9 @@
+from vllm.model_executor.layers.quantization.utils.quant_utils import (
+    get_fp8_min_max,
+)
@@ -73,6 +76,103 @@ def _hadamard128(x):
+# Fused Hadamard-128 rotation and FP8 quantization of the index query.
+@triton.jit
diff -- vllm/models/glm5next/common/attention.py
@@ -38,7 +38,6 @@
-from vllm.models.glm5next.nvidia.ops.kpool_compress import fwht128_quant_fp8
@@ -50,6 +49,11 @@
+if current_platform.is_rocm():
+    from vllm.models.glm5next.amd.ops.kpool_compress import fwht128_quant_fp8
+else:
+    from vllm.models.glm5next.nvidia.ops.kpool_compress import fwht128_quant_fp8
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
