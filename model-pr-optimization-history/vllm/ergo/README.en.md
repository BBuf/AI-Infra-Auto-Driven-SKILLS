# vLLM Amazon Ergo Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `recipes/models/Amazon-FMR/Ergo.yaml` | [#71113](https://github.com/vllm-project/vllm/pull/71113), [#71118](https://github.com/vllm-project/vllm/pull/71118), [#71232](https://github.com/vllm-project/vllm/pull/71232), [#71245](https://github.com/vllm-project/vllm/pull/71245), [#71315](https://github.com/vllm-project/vllm/pull/71315), [#72928](https://github.com/vllm-project/vllm/pull/72928), [#73336](https://github.com/vllm-project/vllm/pull/73336), [#74750](https://github.com/vllm-project/vllm/pull/74750), [#74768](https://github.com/vllm-project/vllm/pull/74768), [#75370](https://github.com/vllm-project/vllm/pull/75370), [#75374](https://github.com/vllm-project/vllm/pull/75374), [#75407](https://github.com/vllm-project/vllm/pull/75407), ... (13 total) |
| `tests/models/ergo/__init__.py` | [#72238](https://github.com/vllm-project/vllm/pull/72238) |
| `tests/models/ergo/amd/__init__.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `tests/models/ergo/amd/mono_reference.py` | [#74450](https://github.com/vllm-project/vllm/pull/74450), [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `tests/models/ergo/amd/test_mono_host.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `tests/models/ergo/amd/test_mono_launch.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `tests/models/ergo/amd/test_mono_layers.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `tests/models/ergo/amd/test_mono_model.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `tests/models/ergo/amd/test_mono_numerics.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493), [#74613](https://github.com/vllm-project/vllm/pull/74613) |
| `tests/models/ergo/nvidia/__init__.py` | [#72238](https://github.com/vllm-project/vllm/pull/72238) |
| `tests/models/ergo/nvidia/specialized_decode/__init__.py` | [#72238](https://github.com/vllm-project/vllm/pull/72238) |
| `tests/models/ergo/nvidia/specialized_decode/test_collectives.py` | [#72238](https://github.com/vllm-project/vllm/pull/72238), [#73069](https://github.com/vllm-project/vllm/pull/73069) |
| `tests/models/ergo/nvidia/specialized_decode/test_kernels.py` | [#72238](https://github.com/vllm-project/vllm/pull/72238), [#72751](https://github.com/vllm-project/vllm/pull/72751), [#72980](https://github.com/vllm-project/vllm/pull/72980), [#73069](https://github.com/vllm-project/vllm/pull/73069) |
| `tests/models/ergo/nvidia/test_moe.py` | [#74387](https://github.com/vllm-project/vllm/pull/74387) |
| `tests/models/ergo/test_amd_kernels_routes.py` | [#74450](https://github.com/vllm-project/vllm/pull/74450) |
| `tests/models/ergo/test_amd_markov_fp32.py` | [#74450](https://github.com/vllm-project/vllm/pull/74450), [#75135](https://github.com/vllm-project/vllm/pull/75135) |
| `tests/models/ergo/test_amd_moe.py` | [#71245](https://github.com/vllm-project/vllm/pull/71245), [#74613](https://github.com/vllm-project/vllm/pull/74613), [#74744](https://github.com/vllm-project/vllm/pull/74744), [#75064](https://github.com/vllm-project/vllm/pull/75064), [#75090](https://github.com/vllm-project/vllm/pull/75090) |
| `tests/models/ergo/test_compressed_tensors_naming.py` | [#74510](https://github.com/vllm-project/vllm/pull/74510) |
| `tests/models/ergo/test_compressed_tensors_nvfp4.py` | [#74510](https://github.com/vllm-project/vllm/pull/74510) |
| `tests/models/ergo/test_mega_moe.py` | [#72649](https://github.com/vllm-project/vllm/pull/72649), [#73564](https://github.com/vllm-project/vllm/pull/73564), [#75064](https://github.com/vllm-project/vllm/pull/75064) |
| `tests/models/ergo/test_strict_thinking.py` | [#72412](https://github.com/vllm-project/vllm/pull/72412) |
| `vllm/models/ergo/__init__.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117), [#71245](https://github.com/vllm-project/vllm/pull/71245) |
| `vllm/models/ergo/amd/__init__.py` | [#71245](https://github.com/vllm-project/vllm/pull/71245) |
| `vllm/models/ergo/amd/akr_attention.py` | [#74450](https://github.com/vllm-project/vllm/pull/74450), [#75090](https://github.com/vllm-project/vllm/pull/75090) |
| `vllm/models/ergo/amd/akr_glue.py` | [#74450](https://github.com/vllm-project/vllm/pull/74450), [#75090](https://github.com/vllm-project/vllm/pull/75090) |
| `vllm/models/ergo/amd/akr_markov_fp32.py` | [#74450](https://github.com/vllm-project/vllm/pull/74450), [#75135](https://github.com/vllm-project/vllm/pull/75135) |
| `vllm/models/ergo/amd/akr_spec.py` | [#74450](https://github.com/vllm-project/vllm/pull/74450), [#75135](https://github.com/vllm-project/vllm/pull/75135) |
| `vllm/models/ergo/amd/attention.py` | [#71245](https://github.com/vllm-project/vllm/pull/71245), [#74450](https://github.com/vllm-project/vllm/pull/74450), [#74493](https://github.com/vllm-project/vllm/pull/74493), [#74613](https://github.com/vllm-project/vllm/pull/74613), [#74744](https://github.com/vllm-project/vllm/pull/74744) |
| `vllm/models/ergo/amd/model.py` | [#71245](https://github.com/vllm-project/vllm/pull/71245), [#74450](https://github.com/vllm-project/vllm/pull/74450), [#74493](https://github.com/vllm-project/vllm/pull/74493), [#74613](https://github.com/vllm-project/vllm/pull/74613), [#74744](https://github.com/vllm-project/vllm/pull/74744) |
| `vllm/models/ergo/amd/moe.py` | [#71245](https://github.com/vllm-project/vllm/pull/71245), [#71315](https://github.com/vllm-project/vllm/pull/71315), [#74450](https://github.com/vllm-project/vllm/pull/74450), [#74493](https://github.com/vllm-project/vllm/pull/74493), [#74613](https://github.com/vllm-project/vllm/pull/74613), [#74744](https://github.com/vllm-project/vllm/pull/74744), [#75064](https://github.com/vllm-project/vllm/pull/75064), [#75090](https://github.com/vllm-project/vllm/pull/75090) |
| `vllm/models/ergo/amd/mono/__init__.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `vllm/models/ergo/amd/mono/base.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `vllm/models/ergo/amd/mono/common/__init__.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `vllm/models/ergo/amd/mono/common/copies.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `vllm/models/ergo/amd/mono/common/epoch.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `vllm/models/ergo/amd/mono/common/guard.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `vllm/models/ergo/amd/mono/common/ops.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `vllm/models/ergo/amd/mono/common/peer.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `vllm/models/ergo/amd/mono/common/plan.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `vllm/models/ergo/amd/mono/common/precompile.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `vllm/models/ergo/amd/mono/common/sync.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `vllm/models/ergo/amd/mono/layer.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `vllm/models/ergo/amd/mono/layout.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `vllm/models/ergo/amd/mono/online_quant.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `vllm/models/ergo/amd/mono/ops.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `vllm/models/ergo/amd/mono/runtime.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `vllm/models/ergo/amd/mono/stages/__init__.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `vllm/models/ergo/amd/mono/stages/allreduce.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `vllm/models/ergo/amd/mono/stages/boundary.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `vllm/models/ergo/amd/mono/stages/experts.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `vllm/models/ergo/amd/mono/stages/front.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `vllm/models/ergo/amd/mono/stages/gemv.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `vllm/models/ergo/amd/mono/stages/route.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `vllm/models/ergo/amd/mono/stages/shared.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `vllm/models/ergo/amd/mono/stages/tpx.py` | [#74493](https://github.com/vllm-project/vllm/pull/74493) |
| `vllm/models/ergo/amd/norm.py` | [#71245](https://github.com/vllm-project/vllm/pull/71245) |
| `vllm/models/ergo/amd/ops/__init__.py` | [#71245](https://github.com/vllm-project/vllm/pull/71245) |
| `vllm/models/ergo/amd/ops/moe.py` | [#71245](https://github.com/vllm-project/vllm/pull/71245), [#74450](https://github.com/vllm-project/vllm/pull/74450), [#75090](https://github.com/vllm-project/vllm/pull/75090) |
| `vllm/models/ergo/amd/ops/norm.py` | [#71245](https://github.com/vllm-project/vllm/pull/71245), [#74450](https://github.com/vllm-project/vllm/pull/74450) |
| `vllm/models/ergo/amd/ops/sequence_parallel.py` | [#74744](https://github.com/vllm-project/vllm/pull/74744) |
| `vllm/models/ergo/configs.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/nvidia/__init__.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/nvidia/attention.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117), [#72158](https://github.com/vllm-project/vllm/pull/72158), [#72370](https://github.com/vllm-project/vllm/pull/72370), [#72649](https://github.com/vllm-project/vllm/pull/72649) |
| `vllm/models/ergo/nvidia/mega_moe.py` | [#72158](https://github.com/vllm-project/vllm/pull/72158), [#72649](https://github.com/vllm-project/vllm/pull/72649), [#73402](https://github.com/vllm-project/vllm/pull/73402), [#73564](https://github.com/vllm-project/vllm/pull/73564) |
| `vllm/models/ergo/nvidia/model.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117), [#72158](https://github.com/vllm-project/vllm/pull/72158), [#72238](https://github.com/vllm-project/vllm/pull/72238), [#72649](https://github.com/vllm-project/vllm/pull/72649) |
| `vllm/models/ergo/nvidia/model_state.py` | [#72238](https://github.com/vllm-project/vllm/pull/72238), [#72751](https://github.com/vllm-project/vllm/pull/72751) |
| `vllm/models/ergo/nvidia/moe.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117), [#72158](https://github.com/vllm-project/vllm/pull/72158), [#72649](https://github.com/vllm-project/vllm/pull/72649), [#72928](https://github.com/vllm-project/vllm/pull/72928), [#74387](https://github.com/vllm-project/vllm/pull/74387), [#74510](https://github.com/vllm-project/vllm/pull/74510) |
| `vllm/models/ergo/nvidia/norm.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117), [#73175](https://github.com/vllm-project/vllm/pull/73175) |
| `vllm/models/ergo/nvidia/ops/__init__.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/nvidia/ops/allreduce_norm.py` | [#72158](https://github.com/vllm-project/vllm/pull/72158) |
| `vllm/models/ergo/nvidia/ops/moe.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/nvidia/ops/norm.py` | [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/ergo/nvidia/specialized_decode/__init__.py` | [#72238](https://github.com/vllm-project/vllm/pull/72238), [#73069](https://github.com/vllm-project/vllm/pull/73069) |
| `vllm/models/ergo/nvidia/specialized_decode/boundary.py` | [#72238](https://github.com/vllm-project/vllm/pull/72238), [#73069](https://github.com/vllm-project/vllm/pull/73069) |
| `vllm/models/ergo/nvidia/specialized_decode/decode.py` | [#72238](https://github.com/vllm-project/vllm/pull/72238), [#72649](https://github.com/vllm-project/vllm/pull/72649), [#72751](https://github.com/vllm-project/vllm/pull/72751), [#72980](https://github.com/vllm-project/vllm/pull/72980), [#73069](https://github.com/vllm-project/vllm/pull/73069) |
| `vllm/models/ergo/nvidia/specialized_decode/drafter/__init__.py` | [#72238](https://github.com/vllm-project/vllm/pull/72238) |
| `vllm/models/ergo/nvidia/specialized_decode/drafter/comm.py` | [#72238](https://github.com/vllm-project/vllm/pull/72238) |
| `vllm/models/ergo/nvidia/specialized_decode/drafter/gqa.py` | [#72238](https://github.com/vllm-project/vllm/pull/72238) |
| `vllm/models/ergo/nvidia/specialized_decode/drafter/markov.py` | [#72238](https://github.com/vllm-project/vllm/pull/72238) |
| `vllm/models/ergo/nvidia/specialized_decode/global_attention.py` | [#72980](https://github.com/vllm-project/vllm/pull/72980), [#73069](https://github.com/vllm-project/vllm/pull/73069), [#77071](https://github.com/vllm-project/vllm/pull/77071) |
| ... | 9 more files omitted from table; all were used for git tracing. |

## PR Coverage Summary

- Git timeline checked through [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a) on 2026-12-26
- Git-traced PRs: 40
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 40
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-12-01 | [#71113](https://github.com/vllm-project/vllm/pull/71113) | merged | [Recipe] Add Ergo | `recipes/models/Amazon-FMR/Ergo.yaml` |
| 2026-12-01 | [#71118](https://github.com/vllm-project/vllm/pull/71118) | merged | [Recipe] Ergo: use the official vllm/vllm-openai:amazon-fmr-ergo image | `recipes/models/Amazon-FMR/Ergo.yaml` |
| 2026-12-04 | [#71117](https://github.com/vllm-project/vllm/pull/71117) | merged | [Model] Add Ergo support | `vllm/models/ergo/nvidia/moe.py`, `vllm/tokenizers/ergo.py`, `vllm/models/ergo/nvidia/model.py` |
| 2026-12-08 | [#72370](https://github.com/vllm-project/vllm/pull/72370) | merged | [Perf][Model] Ergo: fuse QK-norm, RoPE and KV insert | `vllm/models/ergo/nvidia/attention.py` |
| 2026-12-08 | [#72412](https://github.com/vllm-project/vllm/pull/72412) | merged | [Perf][Ergo] Fuse strict thinking logits processor into a single Triton kernel | `tests/models/ergo/test_strict_thinking.py`, `vllm/models/ergo/strict_thinking.py` |
| 2026-12-08 | [#72238](https://github.com/vllm-project/vllm/pull/72238) | merged | [Perf][Model] Ergo: NVIDIA specialized decode | `vllm/models/ergo/nvidia/specialized_decode/routing.py`, `vllm/models/ergo/nvidia/specialized_decode/boundary.py`, `vllm/models/ergo/nvidia/specialized_decode/qkv_front.py` |
| 2026-12-08 | [#71232](https://github.com/vllm-project/vllm/pull/71232) | merged | [Recipe][ROCm] Add Amazon-FMR/Ergo on AMD Instinct MI350X and MI355X | `recipes/models/Amazon-FMR/Ergo.yaml` |
| 2026-12-09 | [#72751](https://github.com/vllm-project/vllm/pull/72751) | merged | [Perf][Model] Ergo: specialized SWA decode attention | `vllm/models/ergo/nvidia/specialized_decode/swa_attention.py`, `vllm/models/ergo/nvidia/specialized_decode/decode.py`, `tests/models/ergo/nvidia/specialized_decode/test_kernels.py` |
| 2026-12-10 | [#73175](https://github.com/vllm-project/vllm/pull/73175) | merged | [Bugfix][Ergo] Update ErgoResidual coefficients in place on reload | `vllm/models/ergo/nvidia/norm.py` |
| 2026-12-10 | [#72649](https://github.com/vllm-project/vllm/pull/72649) | merged | [Perf][Model] Ergo: TRT-LLM MoE below 288 tokens, MegaMoE on the same MXFP4 weights above | `vllm/models/ergo/nvidia/mega_moe.py`, `tests/models/ergo/test_mega_moe.py`, `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py` |
| 2026-12-10 | [#73336](https://github.com/vllm-project/vllm/pull/73336) | merged | [Recipe] Drop `rust_frontend: unsupported` from Flint and ERNIE-5.5-Flash | `recipes/models/Amazon-FMR/Ergo.yaml` |
| 2026-12-10 | [#73402](https://github.com/vllm-project/vllm/pull/73402) | merged | [Bugfix] Update Ergo MegaMoE to the new MXFP4 weight conversion signature | `vllm/models/ergo/nvidia/mega_moe.py` |
| 2026-12-10 | [#72928](https://github.com/vllm-project/vllm/pull/72928) | merged | [Performance] Ergo: run MXFP4xBlockFP8 experts with Humming on Hopper | `vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py`, `vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py`, `vllm/models/ergo/nvidia/moe.py` |
| 2026-12-11 | [#72980](https://github.com/vllm-project/vllm/pull/72980) | merged | [Perf][Model] Ergo: specialized global decode attention | `vllm/models/ergo/nvidia/specialized_decode/global_attention.py`, `tests/models/ergo/nvidia/specialized_decode/test_kernels.py`, `vllm/models/ergo/nvidia/specialized_decode/decode.py` |
| 2026-12-11 | [#73564](https://github.com/vllm-project/vllm/pull/73564) | merged | [Model] Ergo: fuse the online MXFP8 shared expert into MegaMoE | `vllm/models/ergo/nvidia/mega_moe.py`, `tests/models/ergo/test_mega_moe.py` |
| 2026-12-11 | [#73069](https://github.com/vllm-project/vllm/pull/73069) | merged | [Perf][Model] Ergo: specialized decode for several requests | `vllm/models/ergo/nvidia/specialized_decode/boundary.py`, `vllm/models/ergo/nvidia/specialized_decode/decode.py`, `vllm/models/ergo/nvidia/specialized_decode/global_attention.py` |
| 2026-12-11 | [#72841](https://github.com/vllm-project/vllm/pull/72841) | merged | [Bugfix][Parser] Stream Ergo tool-call arguments as generated | `tests/parser/engine/test_ergo.py`, `vllm/parser/ergo.py` |
| 2026-12-12 | [#73751](https://github.com/vllm-project/vllm/pull/73751) | merged | [Bugfix][Parser] Scan JSON-wrapped tool arguments incrementally | `tests/parser/engine/test_ergo.py`, `vllm/parser/ergo.py` |
| 2026-12-14 | [#72158](https://github.com/vllm-project/vllm/pull/72158) | merged | [Perf][Model] Ergo: fuse the TEP decode all-reduce with its boundary norms and MXFP8 quant | `vllm/models/ergo/nvidia/ops/allreduce_norm.py`, `vllm/models/ergo/nvidia/model.py`, `vllm/models/ergo/nvidia/mega_moe.py` |
| 2026-12-14 | [#71245](https://github.com/vllm-project/vllm/pull/71245) | merged | [ROCm][Model] Add Amazon-FMR Ergo for TP8+EP8 and DP8+EP8. | `vllm/models/ergo/amd/moe.py`, `vllm/models/ergo/amd/model.py`, `vllm/models/ergo/amd/ops/moe.py` |
| 2026-12-16 | [#74750](https://github.com/vllm-project/vllm/pull/74750) | merged | [Recipe][ROCm] Ergo MI355X AgentX: amd_kernels routes + monokernel image | `recipes/models/Amazon-FMR/Ergo.yaml` |
| 2026-12-16 | [#74493](https://github.com/vllm-project/vllm/pull/74493) | merged | [ROCm][Ergo] Mono decode megakernel for Ergo on ROCm (--monokernel; by Andy Luo, optimized by Matt Wong) | `vllm/models/ergo/amd/mono/stages/experts.py`, `vllm/models/ergo/amd/mono/layer.py`, `vllm/models/ergo/amd/mono/runtime.py` |
| 2026-12-16 | [#74768](https://github.com/vllm-project/vllm/pull/74768) | merged | [Recipe] Ergo: add GB300 AgentX TP8/EP8 c1 and Dynamo PD presets | `recipes/models/Amazon-FMR/Ergo.yaml` |
| 2026-12-16 | [#74450](https://github.com/vllm-project/vllm/pull/74450) | merged | [ROCm][Ergo] amd_kernels routes for the Ergo TP8/EP8 serving path (draft) | `vllm/models/ergo/amd/akr_spec.py`, `vllm/models/ergo/amd/akr_markov_fp32.py`, `vllm/models/ergo/amd/akr_attention.py` |
| 2026-12-17 | [#74613](https://github.com/vllm-project/vllm/pull/74613) | merged | [ROCm][Ergo] Shard the residual stream by token across TP for large forwards | `vllm/models/ergo/amd/model.py`, `tests/models/ergo/test_amd_moe.py`, `vllm/models/ergo/amd/moe.py` |
| 2026-12-17 | [#75090](https://github.com/vllm-project/vllm/pull/75090) | merged | [ROCm][Ergo] Fused-EP prefill MoE with MXFP8 replicated shared expert and configurable FP8-KV prefill query limit | `vllm/models/ergo/amd/ops/moe.py`, `tests/models/ergo/test_amd_moe.py`, `vllm/models/ergo/amd/moe.py` |
| 2026-12-17 | [#75370](https://github.com/vllm-project/vllm/pull/75370) | merged | [Recipe][ROCm] Ergo MI355X AgentX: image 601890f5, sharded prefill options, per-point retune | `recipes/models/Amazon-FMR/Ergo.yaml` |
| 2026-12-17 | [#75374](https://github.com/vllm-project/vllm/pull/75374) | merged | [Recipe][ROCm] Ergo MI355X AgentX: add the one-hour InferenceX results of #5737 | `recipes/models/Amazon-FMR/Ergo.yaml` |
| 2026-12-18 | [#75407](https://github.com/vllm-project/vllm/pull/75407) | merged | [Recipe][ROCm] Pin Ergo MI355X AgentX to the FP32 ReduceScatter image | `recipes/models/Amazon-FMR/Ergo.yaml` |
| 2026-12-18 | [#75523](https://github.com/vllm-project/vllm/pull/75523) | merged | [Renderer][Entrypoint] Separate RawChatParams from ChatParams | `vllm/renderers/ergo.py` |
| 2026-12-19 | [#74744](https://github.com/vllm-project/vllm/pull/74744) | merged | [ROCm][Ergo] Ulysses attention on the token-sharded residual stream | `tests/models/ergo/test_amd_moe.py`, `vllm/models/ergo/amd/attention.py`, `vllm/models/ergo/amd/model.py` |
| 2026-12-21 | [#75064](https://github.com/vllm-project/vllm/pull/75064) | merged | [ROCm][Ergo] Support MXFP4 experts on gfx1250 | `vllm/model_executor/layers/fused_moe/experts/aiter_mxfp4_w4a8_moe.py`, `tests/models/ergo/test_amd_moe.py`, `vllm/models/ergo/amd/moe.py` |
| 2026-12-21 | [#75135](https://github.com/vllm-project/vllm/pull/75135) | merged | [Spec Decode][ROCm][Ergo] Keep the sharded DSpark Markov route under batch-sharded sampling | `tests/models/ergo/test_amd_markov_fp32.py`, `vllm/models/ergo/amd/akr_markov_fp32.py`, `vllm/models/ergo/amd/akr_spec.py` |
| 2026-12-21 | [#74387](https://github.com/vllm-project/vllm/pull/74387) | merged | [Model][Quantization] Support ModelOpt NVFP4 routed experts in Ergo | `vllm/models/ergo/nvidia/moe.py`, `tests/models/ergo/nvidia/test_moe.py`, `vllm/model_executor/layers/fused_moe/experts/trtllm_nvfp4_moe.py` |
| 2026-12-21 | [#74510](https://github.com/vllm-project/vllm/pull/74510) | merged | [Model] Support compressed-tensors Ergo checkpoints (RedHatAI/Ergo-NVFP4) | `tests/models/ergo/test_compressed_tensors_naming.py`, `tests/models/ergo/test_compressed_tensors_nvfp4.py`, `vllm/models/ergo/nvidia/moe.py` |
| 2026-12-21 | [#71315](https://github.com/vllm-project/vllm/pull/71315) | merged | [ROCm][Model] Ergo on MI300X: Model enablement and Recipe | `vllm/model_executor/layers/fused_moe/experts/aiter_mxfp4_w4a16_moe.py`, `recipes/models/Amazon-FMR/Ergo.yaml`, `vllm/models/ergo/amd/moe.py` |
| 2026-12-22 | [#75736](https://github.com/vllm-project/vllm/pull/75736) | merged | [Bugfix][Parser] Prevent the Ergo tool grammar from masking a second ` ` | `vllm/tool_parsers/ergo_engine_tool_parser.py` |
| 2026-12-22 | [#76939](https://github.com/vllm-project/vllm/pull/76939) | merged | [Recipe] Ergo: add the RedHatAI/Ergo-NVFP4 checkpoint | `recipes/models/Amazon-FMR/Ergo.yaml` |
| 2026-12-23 | [#77071](https://github.com/vllm-project/vllm/pull/77071) | merged | [1/3][Bugfix][Blackwell] Propagate TMEM base and harden tcgen05 lifecycle across _tcgen05 callers | `vllm/models/ergo/nvidia/specialized_decode/global_attention.py` |
| 2026-12-25 | [#75300](https://github.com/vllm-project/vllm/pull/75300) | merged | [Perf][Model] Ergo: don't copy the tokenizer vocabulary on every get_vocab() call | `tests/tokenizers_/test_ergo.py`, `vllm/tokenizers/ergo.py` |

## Per-PR Diff Audit Cards

### PR #71113 - [Recipe] Add Ergo

- Link: https://github.com/vllm-project/vllm/pull/71113
- Status/date: merged / 2026-12-01
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Amazon-FMR/Ergo.yaml`; associated commits `42e38d2eea6c`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +391/-0, 392 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/Amazon-FMR/Ergo.yaml` added +391/-0 (391 lines); hunks: -0,0 +1,391.
- Code diff details:
  - `recipes/models/Amazon-FMR/Ergo.yaml` added +391/-0 (391 lines); hunks: -0,0 +1,391
- Key code excerpts:

```diff
diff -- recipes/models/Amazon-FMR/Ergo.yaml
@@ -0,0 +1,391 @@
+# yaml-language-server: $schema=https://recipes.vllm.ai/recipe.schema.json
+meta:
+  title: "Ergo"
+  slug: "ergo"
+  provider: "Amazon FMR"
+  description: "1.1T-parameter MoE (55B active): 256 non-gated ReLU² experts (top-8) + one shared expert with per-expert output RMSNorm, GQA attention with sliding window on 3 of
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/Amazon-FMR/Ergo.yaml` added +391/-0
- Risk and verification: The matched documentation or recipe is in `recipes/models/Amazon-FMR/Ergo.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #71118 - [Recipe] Ergo: use the official vllm/vllm-openai:amazon-fmr-ergo image

- Link: https://github.com/vllm-project/vllm/pull/71118
- Status/date: merged / 2026-12-01
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Amazon-FMR/Ergo.yaml`; associated commits `d98eaeac8a03`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +3/-4, 23 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/Amazon-FMR/Ergo.yaml` modified +3/-4 (7 lines); hunks: -22,11 +22,10 @@ model:; -366,7 +365,7 @@ presets:.
- Code diff details:
  - `recipes/models/Amazon-FMR/Ergo.yaml` modified +3/-4 (7 lines); hunks: -22,11 +22,10 @@ model:; -366,7 +365,7 @@ presets:
- Key code excerpts:

```diff
diff -- recipes/models/Amazon-FMR/Ergo.yaml
@@ -22,11 +22,10 @@ model:
-  # TODO(public image): replace with the public tag once published.
-  docker_image: "inferactinc/dev:aag-ergo1-day0-x86_64-cu13-7fd7b0f"
+  docker_image: "vllm/vllm-openai:amazon-fmr-ergo"
-      note: "Serve from the Ergo day-0 image; no pip wheel is available yet."
+      note: "Serve from the dedicated Ergo image; no pip wheel is available yet."
@@ -366,7 +365,7 @@ presets:
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/Amazon-FMR/Ergo.yaml` modified +3/-4
- Risk and verification: The matched documentation or recipe is in `recipes/models/Amazon-FMR/Ergo.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #71117 - [Model] Add Ergo support

- Link: https://github.com/vllm-project/vllm/pull/71117
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/ergo/__init__.py`, `vllm/models/ergo/configs.py`, `vllm/models/ergo/nvidia/__init__.py`, `vllm/models/ergo/nvidia/attention.py`, `vllm/models/ergo/nvidia/model.py` and 16 files; associated commits `d6ee23fd2e8e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 77 files, +6840/-279, 8220 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/ergo/nvidia/moe.py` added +312/-0 (312 lines); hunks: -0,0 +1,312; symbols: non_expert_linear_quant_config, ErgoMLP, __init__, forward, touching `non_expert_linear_quant_config, ErgoMLP, __init__`; `vllm/tokenizers/ergo.py` added +265/-0 (265 lines); hunks: -0,0 +1,265; symbols: ErgoTokenizer, from_pretrained, __init__, _is_control_piece, touching `ErgoTokenizer, from_pretrained, __init__`; `vllm/models/ergo/nvidia/model.py` added +255/-0 (255 lines); hunks: -0,0 +1,255; symbols: ErgoDecoderLayer, __init__, forward, ErgoModel, touching `ErgoDecoderLayer, __init__, forward`; `vllm/models/ergo/strict_thinking.py` added +186/-0 (186 lines); hunks: -0,0 +1,186; symbols: _scan_block_end_kernel, scan_block_end, mask_strict_thinking, ErgoStrictThinkingLogitsProcessor, touching `_scan_block_end_kernel, scan_block_end, mask_strict_thinking`.
- Code diff details:
  - `vllm/models/ergo/nvidia/moe.py` added +312/-0 (312 lines); hunks: -0,0 +1,312; symbols: non_expert_linear_quant_config, ErgoMLP, __init__, forward
  - `vllm/tokenizers/ergo.py` added +265/-0 (265 lines); hunks: -0,0 +1,265; symbols: ErgoTokenizer, from_pretrained, __init__, _is_control_piece
  - `vllm/models/ergo/nvidia/model.py` added +255/-0 (255 lines); hunks: -0,0 +1,255; symbols: ErgoDecoderLayer, __init__, forward, ErgoModel
  - `vllm/models/ergo/strict_thinking.py` added +186/-0 (186 lines); hunks: -0,0 +1,186; symbols: _scan_block_end_kernel, scan_block_end, mask_strict_thinking, ErgoStrictThinkingLogitsProcessor
  - `vllm/models/ergo/nvidia/ops/norm.py` added +144/-0 (144 lines); hunks: -0,0 +1,144; symbols: _residual_norm_kernel, _residual_norm_impl, _residual_norm_fake, residual_norm
- Key code excerpts:

```diff
diff -- vllm/models/ergo/nvidia/moe.py
@@ -0,0 +1,312 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Ergo feed-forward layers: the dense ReLU² MLP and the MoE with a per-expert
+output RMSNorm before the top-k sum, plus a shared expert."""
+from collections.abc import Iterable
+import torch
diff -- vllm/tokenizers/ergo.py
@@ -0,0 +1,265 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""SentencePiece tokenizer of Ergo models.
+Ergo frames chat turns with SentencePiece CONTROL pieces, which text never
+encodes to. Decoding keeps them as their piece text unless special tokens are
+skipped, so the output parser can find them.
diff -- vllm/models/ergo/nvidia/model.py
@@ -0,0 +1,255 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/ergo/nvidia/moe.py` added +312/-0; `vllm/tokenizers/ergo.py` added +265/-0; `vllm/models/ergo/nvidia/model.py` added +255/-0; `vllm/models/ergo/strict_thinking.py` added +186/-0; `vllm/models/ergo/nvidia/ops/norm.py` added +144/-0; `vllm/models/ergo/nvidia/attention.py` added +106/-0
  - tests: `tests/tokenizers_/test_ergo.py` added +89/-0
- Risk and verification: The selected diff files include tests in `tests/tokenizers_/test_ergo.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #72370 - [Perf][Model] Ergo: fuse QK-norm, RoPE and KV insert

- Link: https://github.com/vllm-project/vllm/pull/72370
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/ergo/nvidia/attention.py`; associated commits `fb87fa1c2650`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +234/-43, 426 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/ergo/nvidia/attention.py` modified +61/-1 (62 lines); hunks: -7,8 +7,9; -84,9 +85,32 @@ def __init__(; symbols: __init__, forward, _qk_norm_rope_kv_insert, touching `__init__, forward, _qk_norm_rope_kv_insert`.
- Code diff details:
  - `vllm/models/ergo/nvidia/attention.py` modified +61/-1 (62 lines); hunks: -7,8 +7,9; -84,9 +85,32 @@ def __init__(; symbols: __init__, forward, _qk_norm_rope_kv_insert
- Key code excerpts:

```diff
diff -- vllm/models/ergo/nvidia/attention.py
@@ -7,8 +7,9 @@
-from vllm.config import CacheConfig
+from vllm.config import CacheConfig, get_current_vllm_config
+from vllm.model_executor.layers.attention.attention import get_attention_context
@@ -84,9 +85,32 @@ def __init__(
+        # The QK-norm/RoPE kernel can also write K/V to the cache and, for an
+        # FP8 KV cache, emit the FP8 query the attention layer would otherwise
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/ergo/nvidia/attention.py` modified +61/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/ergo/nvidia/attention.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #72412 - [Perf][Ergo] Fuse strict thinking logits processor into a single Triton kernel

- Link: https://github.com/vllm-project/vllm/pull/72412
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/ergo/test_strict_thinking.py`, `vllm/models/ergo/strict_thinking.py`; associated commits `ec3d17cbb9d7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +354/-64, 488 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/ergo/test_strict_thinking.py` added +246/-0 (246 lines); hunks: -0,0 +1,246; symbols: _ref_strict_thinking, test_apply_strict_thinking_matches_reference, t32, test_apply_strict_thinking_empty_batch, touching `_ref_strict_thinking, test_apply_strict_thinking_matches_reference, t32`; `vllm/models/ergo/strict_thinking.py` modified +106/-64 (170 lines); hunks: -27,82 +27,129; -114,10 +161,12 @@ def __init__(self, vllm_config: VllmConfig, req_states: Lo...; symbols: _scan_block_end_kernel, _strict_thinking_kernel, scan_block_end, apply_strict_thinking, touching `_scan_block_end_kernel, _strict_thinking_kernel, scan_block_end`.
- Code diff details:
  - `tests/models/ergo/test_strict_thinking.py` added +246/-0 (246 lines); hunks: -0,0 +1,246; symbols: _ref_strict_thinking, test_apply_strict_thinking_matches_reference, t32, test_apply_strict_thinking_empty_batch
  - `vllm/models/ergo/strict_thinking.py` modified +106/-64 (170 lines); hunks: -27,82 +27,129; -114,10 +161,12 @@ def __init__(self, vllm_config: VllmConfig, req_states: Lo...; symbols: _scan_block_end_kernel, _strict_thinking_kernel, scan_block_end, apply_strict_thinking
- Key code excerpts:

```diff
diff -- tests/models/ergo/test_strict_thinking.py
@@ -0,0 +1,246 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from types import SimpleNamespace
+import numpy as np
+import pytest
+import torch
diff -- vllm/models/ergo/strict_thinking.py
@@ -27,82 +27,129 @@
-@triton.jit
-def _scan_block_end_kernel(
+@triton.jit(
+    do_not_specialize=("num_rows", "num_excluded", "end_id"),
+    do_not_specialize_on_alignment=(
+        "expanded_idx_mapping_ptr",
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/ergo/test_strict_thinking.py` added +246/-0
  - runtime: `vllm/models/ergo/strict_thinking.py` modified +106/-64
- Risk and verification: The selected diff files include tests in `tests/models/ergo/test_strict_thinking.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #72238 - [Perf][Model] Ergo: NVIDIA specialized decode

- Link: https://github.com/vllm-project/vllm/pull/72238
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/ergo/__init__.py`, `tests/models/ergo/nvidia/__init__.py`, `tests/models/ergo/nvidia/specialized_decode/__init__.py`, `tests/models/ergo/nvidia/specialized_decode/test_collectives.py`, `tests/models/ergo/nvidia/specialized_decode/test_kernels.py` and 16 files; associated commits `33fcfc6d2237`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +3665/-0, 3709 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/ergo/nvidia/specialized_decode/routing.py` added +676/-0 (676 lines); hunks: -0,0 +1,676; symbols: metadata_size, _sigmoid, _div_rn, _RoutingKernel, touching `metadata_size, _sigmoid, _div_rn`; `vllm/models/ergo/nvidia/specialized_decode/boundary.py` added +643/-0 (643 lines); hunks: -0,0 +1,643; symbols: tree_row_sum, row_sum, _ErgoBoundaryKernel, __init__, touching `tree_row_sum, row_sum, _ErgoBoundaryKernel`; `vllm/models/ergo/nvidia/specialized_decode/qkv_front.py` added +580/-0 (580 lines); hunks: -0,0 +1,580; symbols: QkvFrontKernel, __init__, __call__, kernel, touching `QkvFrontKernel, __init__, __call__`; `vllm/models/ergo/nvidia/specialized_decode/decode.py` added +445/-0 (445 lines); hunks: -0,0 +1,445; symbols: inverse_scales, layer_metadata, one_request, DecodeLayer, touching `inverse_scales, layer_metadata, one_request`.
- Code diff details:
  - `vllm/models/ergo/nvidia/specialized_decode/routing.py` added +676/-0 (676 lines); hunks: -0,0 +1,676; symbols: metadata_size, _sigmoid, _div_rn, _RoutingKernel
  - `vllm/models/ergo/nvidia/specialized_decode/boundary.py` added +643/-0 (643 lines); hunks: -0,0 +1,643; symbols: tree_row_sum, row_sum, _ErgoBoundaryKernel, __init__
  - `vllm/models/ergo/nvidia/specialized_decode/qkv_front.py` added +580/-0 (580 lines); hunks: -0,0 +1,580; symbols: QkvFrontKernel, __init__, __call__, kernel
  - `vllm/models/ergo/nvidia/specialized_decode/decode.py` added +445/-0 (445 lines); hunks: -0,0 +1,445; symbols: inverse_scales, layer_metadata, one_request, DecodeLayer
  - `vllm/models/ergo/nvidia/specialized_decode/drafter/comm.py` added +438/-0 (438 lines); hunks: -0,0 +1,438; symbols: ArNorm, __init__, __call__, kernel
- Key code excerpts:

```diff
diff -- vllm/models/ergo/nvidia/specialized_decode/routing.py
@@ -0,0 +1,676 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Ergo routing for decode batches of at most 16 tokens, in one launch: the
+sigmoid of the FP32 router logits plus the correction bias, top-8 of 256
+experts, the selected sigmoid scores renormalized and scaled, written as
+global expert ids (int32 [b, 8]) and weights (FP32 [b, 8]), and the TRT-LLM-gen
diff -- vllm/models/ergo/nvidia/specialized_decode/boundary.py
@@ -0,0 +1,643 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""The Ergo sublayer boundary with its all-reduce fused in: one launch per
+boundary, what the stock all-reduce(s) followed by `residual_norm` compute.
+Each rank multicasts its BF16 partial rows into Lamport mailboxes (Muse
+Spark's, `[3, tp, capacity, H]`): the attention boundary's o_proj partial
diff -- vllm/models/ergo/nvidia/specialized_decode/qkv_front.py
@@ -0,0 +1,580 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/ergo/nvidia/specialized_decode/routing.py` added +676/-0; `vllm/models/ergo/nvidia/specialized_decode/boundary.py` added +643/-0; `vllm/models/ergo/nvidia/specialized_decode/qkv_front.py` added +580/-0; `vllm/models/ergo/nvidia/specialized_decode/decode.py` added +445/-0; `vllm/models/ergo/nvidia/specialized_decode/drafter/comm.py` added +438/-0; `vllm/models/ergo/nvidia/specialized_decode/drafter/markov.py` added +336/-0
  - tests: `tests/models/ergo/nvidia/specialized_decode/test_kernels.py` added +159/-0; `tests/models/ergo/nvidia/specialized_decode/test_collectives.py` added +155/-0
- Risk and verification: The selected diff files include tests in `tests/models/ergo/nvidia/specialized_decode/test_kernels.py`, `tests/models/ergo/nvidia/specialized_decode/test_collectives.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #71232 - [Recipe][ROCm] Add Amazon-FMR/Ergo on AMD Instinct MI350X and MI355X

- Status/date: merged / 2026-12-08T00:55:35Z

The Ergo ROCm recipe adds an MXFP4 setup with BF16 activations and TP8, including tool calling and DSpark configurations. The recipe marks MI350X verified and MI355X supported. Check the model-specific image, skipped K/V layers and draft flags before reproducing the upstream run.

`mi355x: supported` · [Changed source: `recipes/models/Amazon-FMR/Ergo.yaml`](https://github.com/vllm-project/vllm/blob/716091df5f0e99dc6e7631964bc9af4ac2f91220/recipes/models/Amazon-FMR/Ergo.yaml) · [Full patch, 129 lines, 1 files, +74/−1](https://github.com/vllm-project/vllm/pull/71232/files)

### PR #72751 - [Perf][Model] Ergo: specialized SWA decode attention

- Link: https://github.com/vllm-project/vllm/pull/72751
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/ergo/nvidia/specialized_decode/test_kernels.py`, `vllm/models/ergo/nvidia/model_state.py`, `vllm/models/ergo/nvidia/specialized_decode/decode.py`, `vllm/models/ergo/nvidia/specialized_decode/qkv_front.py`, `vllm/models/ergo/nvidia/specialized_decode/swa_attention.py`; associated commits `5787df724f32`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +623/-5, 690 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/ergo/nvidia/specialized_decode/swa_attention.py` added +517/-0 (517 lines); hunks: -0,0 +1,517; symbols: padded_tokens, query_groups, unsupported, ErgoSwaKernel, touching `padded_tokens, query_groups, unsupported`; `vllm/models/ergo/nvidia/specialized_decode/decode.py` modified +48/-5 (53 lines); hunks: -55,10 +55,12; -202,6 +204,9 @@ def buffer(name: str, width: int, dtype: torch.dtype) -> tor...; symbols: buffer, prepare_kv, plan, front_unsupported, touching `buffer, prepare_kv, plan`; `tests/models/ergo/nvidia/specialized_decode/test_kernels.py` modified +51/-0 (51 lines); hunks: -157,3 +157,54 @@ def test_qkv_front(m, kind, use_rope):; symbols: test_qkv_front, _fp32_decode_attn_ref, test_swa_attention, touching `test_qkv_front, _fp32_decode_attn_ref, test_swa_attention`; `vllm/models/ergo/nvidia/model_state.py` modified +6/-0 (6 lines); hunks: -12,3 +12,9 @@ def __init__(self, vllm_config, model, encoder_cache, device):; symbols: __init__, initialize_kv_cache, touching `__init__, initialize_kv_cache`.
- Code diff details:
  - `vllm/models/ergo/nvidia/specialized_decode/swa_attention.py` added +517/-0 (517 lines); hunks: -0,0 +1,517; symbols: padded_tokens, query_groups, unsupported, ErgoSwaKernel
  - `vllm/models/ergo/nvidia/specialized_decode/decode.py` modified +48/-5 (53 lines); hunks: -55,10 +55,12; -202,6 +204,9 @@ def buffer(name: str, width: int, dtype: torch.dtype) -> tor...; symbols: buffer, prepare_kv, plan, front_unsupported
  - `tests/models/ergo/nvidia/specialized_decode/test_kernels.py` modified +51/-0 (51 lines); hunks: -157,3 +157,54 @@ def test_qkv_front(m, kind, use_rope):; symbols: test_qkv_front, _fp32_decode_attn_ref, test_swa_attention
  - `vllm/models/ergo/nvidia/model_state.py` modified +6/-0 (6 lines); hunks: -12,3 +12,9 @@ def __init__(self, vllm_config, model, encoder_cache, device):; symbols: __init__, initialize_kv_cache
  - `vllm/models/ergo/nvidia/specialized_decode/qkv_front.py` modified +1/-0 (1 lines); hunks: -252,6 +252,7 @@ def kernel(; symbols: kernel
- Key code excerpts:

```diff
diff -- vllm/models/ergo/nvidia/specialized_decode/swa_attention.py
@@ -0,0 +1,517 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Ergo sliding-window verify-decode attention (SM100/103, BF16 KV HND).
+Cluster-split register-resident m16n8k16 attention (1 sub-page/warp, M=1..16).
+Preloads past KV pages before griddepcontrol.wait() and launches wo early via PDL.
+"""
diff -- vllm/models/ergo/nvidia/specialized_decode/decode.py
@@ -55,10 +55,12 @@
+from vllm.v1.attention.backends.flashinfer import FlashInferTrtllmAPIDecode
+from . import swa_attention as swa
@@ -202,6 +204,9 @@ def buffer(name: str, width: int, dtype: torch.dtype) -> torch.Tensor:
+        self.attn_out = buffer("attn_out", layers[0].attention.q_size, torch.bfloat16)
+        # Per attention layer: why it runs the stock attention (None: ours).
+        self.attn_fallback: dict[str, str | None] = {}
diff -- tests/models/ergo/nvidia/specialized_decode/test_kernels.py
@@ -157,3 +157,54 @@ def test_qkv_front(m, kind, use_rope):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/ergo/nvidia/specialized_decode/swa_attention.py` added +517/-0; `vllm/models/ergo/nvidia/specialized_decode/decode.py` modified +48/-5; `vllm/models/ergo/nvidia/model_state.py` modified +6/-0; `vllm/models/ergo/nvidia/specialized_decode/qkv_front.py` modified +1/-0
  - tests: `tests/models/ergo/nvidia/specialized_decode/test_kernels.py` modified +51/-0
- Risk and verification: The selected diff files include tests in `tests/models/ergo/nvidia/specialized_decode/test_kernels.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #73175 - [Bugfix][Ergo] Update ErgoResidual coefficients in place on reload

- Link: https://github.com/vllm-project/vllm/pull/73175
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/ergo/nvidia/norm.py`; associated commits `25136c519ec1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +48/-4, 75 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/ergo/nvidia/norm.py` modified +11/-4 (15 lines); hunks: -23,19 +23,26 @@ def __init__(self, hidden_size: int) -> None:; symbols: __init__, process_weights_after_loading, touching `__init__, process_weights_after_loading`.
- Code diff details:
  - `vllm/models/ergo/nvidia/norm.py` modified +11/-4 (15 lines); hunks: -23,19 +23,26 @@ def __init__(self, hidden_size: int) -> None:; symbols: __init__, process_weights_after_loading
- Key code excerpts:

```diff
diff -- vllm/models/ergo/nvidia/norm.py
@@ -23,19 +23,26 @@ def __init__(self, hidden_size: int) -> None:
-            "branch_coefficient", torch.empty(hidden_size), persistent=False
+            "branch_coefficient",
+            torch.empty(hidden_size, dtype=torch.float32),
+            persistent=False,
-            "residual_coefficient", torch.empty(hidden_size), persistent=False
+            "residual_coefficient",
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/ergo/nvidia/norm.py` modified +11/-4
- Risk and verification: Runtime changes concentrate in `vllm/models/ergo/nvidia/norm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #72649 - [Perf][Model] Ergo: TRT-LLM MoE below 288 tokens, MegaMoE on the same MXFP4 weights above

- Link: https://github.com/vllm-project/vllm/pull/72649
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/ergo/test_mega_moe.py`, `vllm/models/ergo/nvidia/attention.py`, `vllm/models/ergo/nvidia/mega_moe.py`, `vllm/models/ergo/nvidia/model.py`, `vllm/models/ergo/nvidia/moe.py` and 6 files; associated commits `38e6a73a7631`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +1408/-107, 2044 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/ergo/nvidia/mega_moe.py` added +489/-0 (489 lines); hunks: -0,0 +1,489; symbols: trtllm_max_tokens, _check_online_mxfp8, _weight_format, ErgoMegaMoEExperts, touching `trtllm_max_tokens, _check_online_mxfp8, _weight_format`; `tests/models/ergo/test_mega_moe.py` added +388/-0 (388 lines); hunks: -0,0 +1,388; symbols: _has_relu2_mega_moe, _write_checkpoint, w, linear, touching `_has_relu2_mega_moe, _write_checkpoint, w`; `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py` modified +138/-19 (157 lines); hunks: -47,22 +47,23; -75,6 +76,15 @@ def __post_init__(self) -> None:; symbols: MegaMoEActivation, __post_init__, is_gated, kernel_kwargs, touching `MegaMoEActivation, __post_init__, is_gated`; `vllm/models/ergo/nvidia/moe.py` modified +82/-29 (111 lines); hunks: -8,6 +8,7; -44,6 +45,9; symbols: non_expert_linear_quant_config, ErgoSharedExpert, __init__, forward, touching `non_expert_linear_quant_config, ErgoSharedExpert, __init__`.
- Code diff details:
  - `vllm/models/ergo/nvidia/mega_moe.py` added +489/-0 (489 lines); hunks: -0,0 +1,489; symbols: trtllm_max_tokens, _check_online_mxfp8, _weight_format, ErgoMegaMoEExperts
  - `tests/models/ergo/test_mega_moe.py` added +388/-0 (388 lines); hunks: -0,0 +1,388; symbols: _has_relu2_mega_moe, _write_checkpoint, w, linear
  - `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py` modified +138/-19 (157 lines); hunks: -47,22 +47,23; -75,6 +76,15 @@ def __post_init__(self) -> None:; symbols: MegaMoEActivation, __post_init__, is_gated, kernel_kwargs
  - `vllm/models/ergo/nvidia/moe.py` modified +82/-29 (111 lines); hunks: -8,6 +8,7; -44,6 +45,9; symbols: non_expert_linear_quant_config, ErgoSharedExpert, __init__, forward
  - `vllm/models/ergo/nvidia/model.py` modified +98/-12 (110 lines); hunks: -4,6 +4,12; -12,7 +18,9; symbols: use_sequence_parallel, ErgoDecoderLayer, __init__, forward
- Key code excerpts:

```diff
diff -- vllm/models/ergo/nvidia/mega_moe.py
@@ -0,0 +1,489 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Ergo's MoE on one DeepGEMM MegaMoE launch (`--moe-backend
+deep_gemm_mega_moe`): the routed ReLU² experts, the BF16 shared expert and
+every per-expert output RMSNorm. MXFP4 at TEP4/TEP8 runs small replicated
+steps on TRT-LLM over the same weights."""
diff -- tests/models/ergo/test_mega_moe.py
@@ -0,0 +1,388 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Ergo on DeepGEMM MegaMoE through the engine, against DeepGEMM FusedMoE on
+the same online MXFP8 experts, on a tiny random checkpoint: the prompt
+logprobs of both, each position conditioned on the same prompt."""
+import asyncio
diff -- vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py
@@ -47,22 +47,23 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/ergo/nvidia/mega_moe.py` added +489/-0; `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py` modified +138/-19; `vllm/models/ergo/nvidia/moe.py` modified +82/-29; `vllm/models/ergo/nvidia/model.py` modified +98/-12; `vllm/models/ergo/nvidia/attention.py` modified +61/-19; `vllm/models/ergo/nvidia/specialized_decode/decode.py` modified +4/-4
  - tests: `tests/models/ergo/test_mega_moe.py` added +388/-0; `tests/kernels/moe/test_deep_gemm_mega_moe.py` modified +130/-22
- Risk and verification: The selected diff files include tests in `tests/models/ergo/test_mega_moe.py`, `tests/kernels/moe/test_deep_gemm_mega_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #73336 - [Recipe] Drop `rust_frontend: unsupported` from Flint and ERNIE-5.5-Flash

- Link: https://github.com/vllm-project/vllm/pull/73336
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Amazon-FMR/Ergo.yaml`; associated commits `22e5fa613420`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +2/-10, 54 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/Amazon-FMR/Ergo.yaml` modified +0/-2 (2 lines); hunks: -201,7 +201,6 @@ presets:; -400,7 +399,6 @@ presets:.
- Code diff details:
  - `recipes/models/Amazon-FMR/Ergo.yaml` modified +0/-2 (2 lines); hunks: -201,7 +201,6 @@ presets:; -400,7 +399,6 @@ presets:
- Key code excerpts:

```diff
diff -- recipes/models/Amazon-FMR/Ergo.yaml
@@ -201,7 +201,6 @@ presets:
-      VLLM_USE_RUST_FRONTEND: "1"
@@ -400,7 +399,6 @@ presets:
-      VLLM_USE_RUST_FRONTEND: "1"
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/Amazon-FMR/Ergo.yaml` modified +0/-2
- Risk and verification: The matched documentation or recipe is in `recipes/models/Amazon-FMR/Ergo.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #73402 - [Bugfix] Update Ergo MegaMoE to the new MXFP4 weight conversion signature

- Link: https://github.com/vllm-project/vllm/pull/73402
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/ergo/nvidia/mega_moe.py`; associated commits `07791e1530c6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +4/-1, 21 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/ergo/nvidia/mega_moe.py` modified +4/-1 (5 lines); hunks: -29,6 +29,9; -262,9 +265,9 @@ def process_weights_after_loading(self) -> None:; symbols: process_weights_after_loading, touching `process_weights_after_loading`.
- Code diff details:
  - `vllm/models/ergo/nvidia/mega_moe.py` modified +4/-1 (5 lines); hunks: -29,6 +29,9; -262,9 +265,9 @@ def process_weights_after_loading(self) -> None:; symbols: process_weights_after_loading
- Key code excerpts:

```diff
diff -- vllm/models/ergo/nvidia/mega_moe.py
@@ -29,6 +29,9 @@
+from vllm.model_executor.layers.fused_moe.experts.trtllm_mxfp4_moe import (
+    TrtLlmMxfp4Mxfp8ExpertsModular,
+)
@@ -262,9 +265,9 @@ def process_weights_after_loading(self) -> None:
+            TrtLlmMxfp4Mxfp8ExpertsModular,
-            _cache_permute_indices={},
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/ergo/nvidia/mega_moe.py` modified +4/-1
- Risk and verification: Runtime changes concentrate in `vllm/models/ergo/nvidia/mega_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #72928 - [Performance] Ergo: run MXFP4xBlockFP8 experts with Humming on Hopper

- Link: https://github.com/vllm-project/vllm/pull/72928
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Amazon-FMR/Ergo.yaml`, `vllm/models/ergo/nvidia/moe.py`; associated commits `0a48cf7b8270`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +235/-80, 529 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py` modified +26/-0 (26 lines); hunks: -30,6 +30,10; -985,6 +989,19 @@ def apply(; symbols: apply, touching `apply`; `vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py` modified +3/-9 (12 lines); hunks: -20,7 +20,7; -524,15 +524,9 @@ def apply(; symbols: apply, touching `apply`; `vllm/models/ergo/nvidia/moe.py` modified +7/-1 (8 lines); hunks: -23,6 +23,10; -250,14 +254,16 @@ def process_weights_after_loading(self) -> None:; symbols: process_weights_after_loading, touching `process_weights_after_loading`; `recipes/models/Amazon-FMR/Ergo.yaml` modified +2/-5 (7 lines); hunks: -377,7 +377,7 @@ presets:; -390,9 +390,6 @@ presets:.
- Code diff details:
  - `vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py` modified +26/-0 (26 lines); hunks: -30,6 +30,10; -985,6 +989,19 @@ def apply(; symbols: apply
  - `vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py` modified +3/-9 (12 lines); hunks: -20,7 +20,7; -524,15 +524,9 @@ def apply(; symbols: apply
  - `vllm/models/ergo/nvidia/moe.py` modified +7/-1 (8 lines); hunks: -23,6 +23,10; -250,14 +254,16 @@ def process_weights_after_loading(self) -> None:; symbols: process_weights_after_loading
  - `recipes/models/Amazon-FMR/Ergo.yaml` modified +2/-5 (7 lines); hunks: -377,7 +377,7 @@ presets:; -390,9 +390,6 @@ presets:
  - `tests/kernels/moe/test_moe.py` modified +100/-43 (143 lines); hunks: -1760,11 +1760,11 @@ def test_fused_marlin_moe_non_gated(; -1797,16 +1797,17 @@ def _make_humming_indexed_experts(activation: MoEActivat...; symbols: test_fused_marlin_moe_non_gated, _make_humming_indexed_experts, _make_humming_experts
- Key code excerpts:

```diff
diff -- vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py
@@ -30,6 +30,10 @@
+from vllm.model_executor.layers.fused_moe.moe_output import (
+    permuted_moe_output,
+    route_major_moe_output,
+)
@@ -985,6 +989,19 @@ def apply(
+        if self._uses_post_gemm2_hook(topk_ids.size(0)):
diff -- vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py
@@ -20,7 +20,7 @@
-from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
+from vllm.model_executor.layers.fused_moe.moe_output import permuted_moe_output
@@ -524,15 +524,9 @@ def apply(
-            is_local = topk_ids >= 0
-            if expert_map is not None:
-                is_local &= expert_map[topk_ids.clamp(min=0)] >= 0
diff -- vllm/models/ergo/nvidia/moe.py
@@ -23,6 +23,10 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py` modified +26/-0; `vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py` modified +3/-9; `vllm/models/ergo/nvidia/moe.py` modified +7/-1
  - docs: `recipes/models/Amazon-FMR/Ergo.yaml` modified +2/-5
  - tests: `tests/kernels/moe/test_moe.py` modified +100/-43
- Risk and verification: The selected diff files include tests in `tests/kernels/moe/test_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #72980 - [Perf][Model] Ergo: specialized global decode attention

- Link: https://github.com/vllm-project/vllm/pull/72980
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/ergo/nvidia/specialized_decode/test_kernels.py`, `vllm/models/ergo/nvidia/specialized_decode/decode.py`, `vllm/models/ergo/nvidia/specialized_decode/global_attention.py`; associated commits `c41cd1b6d11b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +1135/-13, 1198 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/ergo/nvidia/specialized_decode/global_attention.py` added +978/-0 (978 lines); hunks: -0,0 +1,978; symbols: ErgoGlobalAttnKernel, __init__, __call__, main_kernel, touching `ErgoGlobalAttnKernel, __init__, __call__`; `tests/models/ergo/nvidia/specialized_decode/test_kernels.py` modified +102/-0 (102 lines); hunks: -208,3 +208,105 @@ def test_swa_attention(m, page, seq_len):; symbols: test_swa_attention, _global_case, _write_kv, _run_global, touching `test_swa_attention, _global_case, _write_kv`; `vllm/models/ergo/nvidia/specialized_decode/decode.py` modified +31/-13 (44 lines); hunks: -6,7 +6,8; -59,6 +60,7; symbols: buffer, prepare_kv, plan, attention, touching `buffer, prepare_kv, plan`.
- Code diff details:
  - `vllm/models/ergo/nvidia/specialized_decode/global_attention.py` added +978/-0 (978 lines); hunks: -0,0 +1,978; symbols: ErgoGlobalAttnKernel, __init__, __call__, main_kernel
  - `tests/models/ergo/nvidia/specialized_decode/test_kernels.py` modified +102/-0 (102 lines); hunks: -208,3 +208,105 @@ def test_swa_attention(m, page, seq_len):; symbols: test_swa_attention, _global_case, _write_kv, _run_global
  - `vllm/models/ergo/nvidia/specialized_decode/decode.py` modified +31/-13 (44 lines); hunks: -6,7 +6,8; -59,6 +60,7; symbols: buffer, prepare_kv, plan, attention
- Key code excerpts:

```diff
diff -- vllm/models/ergo/nvidia/specialized_decode/global_attention.py
@@ -0,0 +1,978 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Ergo BF16-Q FP8-KV global verify-decode attention (SM100/103 tcgen05 kind::f16).
+One request verifying q_tokens <= 10 tokens, 8 query heads sharing one KV head of 128,
+paged FP8 E4M3 K|V. Query rows (token * 8 + head, <= 80) sit on MMA M / TMEM
+lanes, so each softmax thread owns one row: row max and sum stay thread-local.
diff -- tests/models/ergo/nvidia/specialized_decode/test_kernels.py
@@ -208,3 +208,105 @@ def test_swa_attention(m, page, seq_len):
+def _global_case(m, seq_len, seed):
+    """q, a page-shuffled FP8 cache (128-slot pages) whose unwritten slots hold
+    FP8 NaN (0x7F), its block table, and the cache's K|V rows in sequence order."""
+    dev = torch.device("cuda")
+    gen = torch.Generator(device=dev).manual_seed(seed)
+    page, spare = 128, 3
diff -- vllm/models/ergo/nvidia/specialized_decode/decode.py
@@ -6,7 +6,8 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/ergo/nvidia/specialized_decode/global_attention.py` added +978/-0; `vllm/models/ergo/nvidia/specialized_decode/decode.py` modified +31/-13
  - tests: `tests/models/ergo/nvidia/specialized_decode/test_kernels.py` modified +102/-0
- Risk and verification: The selected diff files include tests in `tests/models/ergo/nvidia/specialized_decode/test_kernels.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #73564 - [Model] Ergo: fuse the online MXFP8 shared expert into MegaMoE

- Link: https://github.com/vllm-project/vllm/pull/73564
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/ergo/test_mega_moe.py`, `vllm/models/ergo/nvidia/mega_moe.py`; associated commits `948d85a3e288`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +113/-27, 275 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/ergo/nvidia/mega_moe.py` modified +66/-16 (82 lines); hunks: -1,9 +1,9; -47,6 +47,7; symbols: trtllm_max_tokens, _online_config, _shared_expert_spec, _check_online_mxfp8, touching `trtllm_max_tokens, _online_config, _shared_expert_spec`; `tests/models/ergo/test_mega_moe.py` modified +43/-8 (51 lines); hunks: -176,6 +176,16 @@ def _mega_moe_layout(model) -> tuple[bool, list[bool]]:; -232,10 +242,12 @@ def _prompt_logprobs(request_outputs) -> torch.Tensor:; symbols: _mega_moe_layout, _fused_shared_dtypes, _binds_gemm_rs, _prompt_logprobs, touching `_mega_moe_layout, _fused_shared_dtypes, _binds_gemm_rs`.
- Code diff details:
  - `vllm/models/ergo/nvidia/mega_moe.py` modified +66/-16 (82 lines); hunks: -1,9 +1,9; -47,6 +47,7; symbols: trtllm_max_tokens, _online_config, _shared_expert_spec, _check_online_mxfp8
  - `tests/models/ergo/test_mega_moe.py` modified +43/-8 (51 lines); hunks: -176,6 +176,16 @@ def _mega_moe_layout(model) -> tuple[bool, list[bool]]:; -232,10 +242,12 @@ def _prompt_logprobs(request_outputs) -> torch.Tensor:; symbols: _mega_moe_layout, _fused_shared_dtypes, _binds_gemm_rs, _prompt_logprobs
- Key code excerpts:

```diff
diff -- vllm/models/ergo/nvidia/mega_moe.py
@@ -1,9 +1,9 @@
-deep_gemm_mega_moe`): the routed ReLU² experts, the BF16 shared expert and
-every per-expert output RMSNorm. MXFP4 at TEP4/TEP8 runs small replicated
-steps on TRT-LLM over the same weights."""
+deep_gemm_mega_moe`): the routed ReLU² experts, the shared expert (BF16 or
+online MXFP8) and every per-expert output RMSNorm. MXFP4 at TEP4/TEP8 runs
+small replicated steps on TRT-LLM over the same weights."""
diff -- tests/models/ergo/test_mega_moe.py
@@ -176,6 +176,16 @@ def _mega_moe_layout(model) -> tuple[bool, list[bool]]:
+def _fused_shared_dtypes(model) -> set[torch.dtype]:
+    from vllm.models.ergo.nvidia.mega_moe import ErgoMegaMoE
+    return {
+        m.feed_forward.experts.shared_l1_weight.dtype
+        for m in model.model.layers
+        if isinstance(m.feed_forward, ErgoMegaMoE)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/ergo/nvidia/mega_moe.py` modified +66/-16
  - tests: `tests/models/ergo/test_mega_moe.py` modified +43/-8
- Risk and verification: The selected diff files include tests in `tests/models/ergo/test_mega_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #73069 - [Perf][Model] Ergo: specialized decode for several requests

- Link: https://github.com/vllm-project/vllm/pull/73069
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/ergo/nvidia/specialized_decode/test_collectives.py`, `tests/models/ergo/nvidia/specialized_decode/test_kernels.py`, `vllm/models/ergo/nvidia/specialized_decode/__init__.py`, `vllm/models/ergo/nvidia/specialized_decode/boundary.py`, `vllm/models/ergo/nvidia/specialized_decode/decode.py` and 8 files; associated commits `81444e56e051`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +537/-323, 1648 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/ergo/nvidia/specialized_decode/boundary.py` modified +138/-149 (287 lines); hunks: -20,18 +20,13; -144,7 +139,7 @@ def __init__(; symbols: __init__, __call__, consume, touching `__init__, __call__, consume`; `vllm/models/ergo/nvidia/specialized_decode/decode.py` modified +112/-59 (171 lines); hunks: -1,15 +1,17; -18,8 +20,8; symbols: layer_metadata, one_request, uniform_decode, Gemm, touching `layer_metadata, one_request, uniform_decode`; `vllm/models/ergo/nvidia/specialized_decode/global_attention.py` modified +125/-40 (165 lines); hunks: -2,8 +2,8; -13,10 +13,12; symbols: __call__, main_kernel, touching `__call__, main_kernel`; `tests/models/ergo/nvidia/specialized_decode/test_kernels.py` modified +86/-26 (112 lines); hunks: -115,7 +115,8 @@ def test_router(b, layout):; -140,6 +141,8 @@ def test_qkv_front(m, kind, use_rope):; symbols: test_router, test_qkv_front, _fp32_decode_attn_ref, test_swa_attention, touching `test_router, test_qkv_front, _fp32_decode_attn_ref`.
- Code diff details:
  - `vllm/models/ergo/nvidia/specialized_decode/boundary.py` modified +138/-149 (287 lines); hunks: -20,18 +20,13; -144,7 +139,7 @@ def __init__(; symbols: __init__, __call__, consume
  - `vllm/models/ergo/nvidia/specialized_decode/decode.py` modified +112/-59 (171 lines); hunks: -1,15 +1,17; -18,8 +20,8; symbols: layer_metadata, one_request, uniform_decode, Gemm
  - `vllm/models/ergo/nvidia/specialized_decode/global_attention.py` modified +125/-40 (165 lines); hunks: -2,8 +2,8; -13,10 +13,12; symbols: __call__, main_kernel
  - `tests/models/ergo/nvidia/specialized_decode/test_kernels.py` modified +86/-26 (112 lines); hunks: -115,7 +115,8 @@ def test_router(b, layout):; -140,6 +141,8 @@ def test_qkv_front(m, kind, use_rope):; symbols: test_router, test_qkv_front, _fp32_decode_attn_ref, test_swa_attention
  - `vllm/models/ergo/nvidia/specialized_decode/swa_attention.py` modified +26/-26 (52 lines); hunks: -33,12 +33,8; -76,7 +72,6 @@ def __init__(self, window: int, page_slots: int, query_rows: i...; symbols: padded_tokens, query_groups, unsupported, __init__
- Key code excerpts:

```diff
diff -- vllm/models/ergo/nvidia/specialized_decode/boundary.py
@@ -20,18 +20,13 @@
-The MoE boundary first finalizes and publishes this rank's routed partial
-itself: per token, the sum over its local routes of
-`weight * bf16(route * rsqrt(mean(route**2) + eps) * expert_norm[slot])`
-(the stock `fused_post_expert_finalize` with `round_routes`; each route's
-sum of squares is the cluster's 32 warp sums exchanged through distributed
-shared memory), multicast into this rank's slot. Its CTAs are the routed
diff -- vllm/models/ergo/nvidia/specialized_decode/decode.py
@@ -1,15 +1,17 @@
-"""The Ergo specialized decode executor over the stock backbone: one request
-verifying q tokens at TP8 with EP8 experts, two fused boundaries per layer.
+"""The Ergo specialized decode executor over the stock backbone: uniform
+decode steps (every request verifying q tokens) at TP8 with EP8 experts, two
+fused boundaries per layer. A captured step of b rows runs here when every
+kernel takes b rows; others run stock.
diff -- vllm/models/ergo/nvidia/specialized_decode/global_attention.py
@@ -2,8 +2,8 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/ergo/nvidia/specialized_decode/boundary.py` modified +138/-149; `vllm/models/ergo/nvidia/specialized_decode/decode.py` modified +112/-59; `vllm/models/ergo/nvidia/specialized_decode/global_attention.py` modified +125/-40; `vllm/models/ergo/nvidia/specialized_decode/swa_attention.py` modified +26/-26; `vllm/models/ergo/nvidia/specialized_decode/__init__.py` modified +29/-10; `vllm/models/ergo/nvidia/specialized_decode/qkv_front.py` modified +9/-7
  - tests: `tests/models/ergo/nvidia/specialized_decode/test_kernels.py` modified +86/-26; `tests/models/ergo/nvidia/specialized_decode/test_collectives.py` modified +12/-6
- Risk and verification: The selected diff files include tests in `tests/models/ergo/nvidia/specialized_decode/test_kernels.py`, `tests/models/ergo/nvidia/specialized_decode/test_collectives.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #72841 - [Bugfix][Parser] Stream Ergo tool-call arguments as generated

- Link: https://github.com/vllm-project/vllm/pull/72841
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/parser/ergo.py`; associated commits `a86a7c071617`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +123/-80, 322 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/parser/engine/test_ergo.py` modified +40/-7 (47 lines); hunks: -3,8 +3,6; -93,8 +91,45 @@ def test_reasoning_content_and_tool_call(tokenizer, streaming):; symbols: test_reasoning_content_and_tool_call, test_tool_call_arguments_stream_as_generated, test_schema_coercion_keeps_streamed_arguments_complete, test_forced_tool_call_is_constrained_to_the_native_format, touching `test_reasoning_content_and_tool_call, test_tool_call_arguments_stream_as_generated, test_schema_coercion_keeps_streamed_arguments_complete`; `vllm/parser/ergo.py` modified +5/-7 (12 lines); hunks: -12,7 +12,6; -22,7 +21,7; symbols: _ergo_arg_converter, _drop, ergo_config, touching `_ergo_arg_converter, _drop, ergo_config`.
- Code diff details:
  - `tests/parser/engine/test_ergo.py` modified +40/-7 (47 lines); hunks: -3,8 +3,6; -93,8 +91,45 @@ def test_reasoning_content_and_tool_call(tokenizer, streaming):; symbols: test_reasoning_content_and_tool_call, test_tool_call_arguments_stream_as_generated, test_schema_coercion_keeps_streamed_arguments_complete, test_forced_tool_call_is_constrained_to_the_native_format
  - `vllm/parser/ergo.py` modified +5/-7 (12 lines); hunks: -12,7 +12,6; -22,7 +21,7; symbols: _ergo_arg_converter, _drop, ergo_config
- Key code excerpts:

```diff
diff -- tests/parser/engine/test_ergo.py
@@ -3,8 +3,6 @@
-import json
@@ -93,8 +91,45 @@ def test_reasoning_content_and_tool_call(tokenizer, streaming):
-    # Arguments are re-serialized with JSON's default separators.
-    assert calls == [{"name": "f", "arguments": json.dumps({"x": 1})}]
+    assert calls == [{"name": "f", "arguments": '{"x":1}'}]
+@pytest.mark.parametrize("content", ["x = 1\\n", "x = 1\\n" * 2000])
diff -- vllm/parser/ergo.py
@@ -12,7 +12,6 @@
-import json
@@ -22,7 +21,7 @@
-from vllm.parser.utils import extract_json_member_object
+from vllm.parser.utils import extract_json_member_object, json_member_value_extender
@@ -40,11 +39,8 @@
-    # Arguments are sent once complete, re-serialized like the reference.
```

- Extracted files (not manually reviewed):
  - tests: `tests/parser/engine/test_ergo.py` modified +40/-7
  - runtime: `vllm/parser/ergo.py` modified +5/-7
- Risk and verification: The selected diff files include tests in `tests/parser/engine/test_ergo.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #73751 - [Bugfix][Parser] Scan JSON-wrapped tool arguments incrementally

- Link: https://github.com/vllm-project/vllm/pull/73751
- Status/date: merged / 2026-12-12
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/parser/ergo.py`; associated commits `8498899ac1dd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +349/-33, 551 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/parser/engine/test_ergo.py` modified +50/-0 (50 lines); hunks: -3,6 +3,8; -285,3 +287,51 @@ def test_text_between_calls_rejects_other_control_ids(token...; symbols: test_text_between_calls_rejects_other_control_ids, test_tool_call_argument_scan_grows_linearly, counting_extract, counting_safe_prefix, touching `test_text_between_calls_rejects_other_control_ids, test_tool_call_argument_scan_grows_linearly, counting_extract`; `vllm/parser/ergo.py` modified +1/-0 (1 lines); hunks: -85,6 +85,7 @@ def ergo_config() -> ParserEngineConfig:; symbols: ergo_config, touching `ergo_config`.
- Code diff details:
  - `tests/parser/engine/test_ergo.py` modified +50/-0 (50 lines); hunks: -3,6 +3,8; -285,3 +287,51 @@ def test_text_between_calls_rejects_other_control_ids(token...; symbols: test_text_between_calls_rejects_other_control_ids, test_tool_call_argument_scan_grows_linearly, counting_extract, counting_safe_prefix
  - `vllm/parser/ergo.py` modified +1/-0 (1 lines); hunks: -85,6 +85,7 @@ def ergo_config() -> ParserEngineConfig:; symbols: ergo_config
- Key code excerpts:

```diff
diff -- tests/parser/engine/test_ergo.py
@@ -3,6 +3,8 @@
+import json
@@ -285,3 +287,51 @@ def test_text_between_calls_rejects_other_control_ids(tokenizer):
+@pytest.mark.parametrize("shape", ["member_before_arguments", "many_members"])
+def test_tool_call_argument_scan_grows_linearly(tokenizer, monkeypatch, shape):
+    import vllm.parser.ergo as ergo_module
+    from vllm.parser.engine.parser_engine import ParserEngine
diff -- vllm/parser/ergo.py
@@ -85,6 +85,7 @@ def ergo_config() -> ParserEngineConfig:
+        arg_member_key="arguments",
```

- Extracted files (not manually reviewed):
  - tests: `tests/parser/engine/test_ergo.py` modified +50/-0
  - runtime: `vllm/parser/ergo.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/parser/engine/test_ergo.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #72158 - [Perf][Model] Ergo: fuse the TEP decode all-reduce with its boundary norms and MXFP8 quant

- Link: https://github.com/vllm-project/vllm/pull/72158
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/ergo/nvidia/attention.py`, `vllm/models/ergo/nvidia/mega_moe.py`, `vllm/models/ergo/nvidia/model.py`, `vllm/models/ergo/nvidia/moe.py`, `vllm/models/ergo/nvidia/ops/allreduce_norm.py`; associated commits `bded28aa0650`
- Generated inventory (not a manual audit): GitHub files API, 10 files, +1029/-53, 1374 patch lines available.

- `vllm/models/ergo/nvidia/ops/allreduce_norm.py` added +201/-0 (201 lines); hunks: -0,0 +1,201; symbols: Mxfp8Input, ErgoAllReduceWorkspace, create, __init__
- `vllm/models/ergo/nvidia/model.py` modified +55/-12 (67 lines); hunks: -13,13 +13,15; -46,6 +48,7; symbols: __init__, forward
- `vllm/models/ergo/nvidia/mega_moe.py` modified +36/-14 (50 lines); hunks: -15,7 +15,6; -47,6 +46,7; symbols: forward_trtllm, __init__, load_weights, forward
- `vllm/models/ergo/nvidia/moe.py` modified +19/-14 (33 lines); hunks: -38,6 +38,7; -99,7 +100,7 @@ def __init__(; symbols: __init__, forward
- `vllm/models/ergo/nvidia/attention.py` modified +5/-13 (18 lines); hunks: -8,7 +8,6; -34,14 +33,12 @@ def __init__(; symbols: __init__, forward
- `tests/kernels/test_ergo_allreduce_norm.py` added +155/-0 (155 lines); hunks: -0,0 +1,155; symbols: _worker, reduce, check_mxfp8, check

```diff
diff -- vllm/models/ergo/nvidia/ops/allreduce_norm.py
@@ -0,0 +1,201 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Ergo's TP all-reduce fused with its sublayer boundary (`residual_norm`).
+The branch's bf16 partial rows (and, at the MoE boundary, the shared
+expert's) are summed in rank order in fp32 over MNNVL Lamport buffers and
+rounded once to bf16, then the boundary runs. Small batches reduce one-shot,
diff -- vllm/models/ergo/nvidia/model.py
@@ -13,13 +13,15 @@
+from functools import partial
+from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group
@@ -46,6 +48,7 @@
+from .ops.allreduce_norm import ErgoAllReduceWorkspace, allreduce_residual_norm
@@ -72,8 +75,8 @@ def __init__(
-        sequence_parallel: bool,
diff -- vllm/models/ergo/nvidia/mega_moe.py
@@ -15,7 +15,6 @@
```

### PR #71245 - [ROCm][Model] Add Amazon-FMR Ergo for TP8+EP8 and DP8+EP8.

- Link: https://github.com/vllm-project/vllm/pull/71245
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Amazon-FMR/Ergo.yaml`, `tests/models/ergo/test_amd_moe.py`, `vllm/models/ergo/__init__.py`, `vllm/models/ergo/amd/__init__.py`, `vllm/models/ergo/amd/attention.py` and 11 files; associated commits `39bd8d5612c4`
- Generated inventory (not a manual audit): GitHub files API, 21 files, +1467/-38, 1791 patch lines available.

- `vllm/models/ergo/amd/moe.py` added +451/-0 (451 lines); hunks: -0,0 +1,451; symbols: non_expert_linear_quant_config, ErgoMLP, __init__, forward
- `vllm/models/ergo/amd/model.py` added +255/-0 (255 lines); hunks: -0,0 +1,255; symbols: ErgoDecoderLayer, __init__, forward, ErgoModel
- `vllm/models/ergo/amd/ops/moe.py` added +157/-0 (157 lines); hunks: -0,0 +1,157; symbols: _pack_routes_kernel, pack_routes, _relu2_routes_block_m, rocm_aiter_relu2_mxfp4_routes
- `vllm/models/ergo/amd/ops/norm.py` added +144/-0 (144 lines); hunks: -0,0 +1,144; symbols: _residual_norm_kernel, _residual_norm_impl, _residual_norm_fake, residual_norm
- `tests/models/ergo/test_amd_moe.py` added +110/-0 (110 lines); hunks: -0,0 +1,110; symbols: _on_gfx950, _mxfp4_grid_weight, _write_mxfp4_grid_checkpoint, _experts_types
- `vllm/models/ergo/amd/attention.py` added +106/-0 (106 lines); hunks: -0,0 +1,106; symbols: ErgoAttention, __init__, forward
- `vllm/models/ergo/amd/norm.py` added +48/-0 (48 lines); hunks: -0,0 +1,48; symbols: ErgoNormScale, __init__, ErgoResidual, process_weights_after_loading
- `vllm/model_executor/layers/fused_moe/experts/rocm_aiter_moe.py` modified +43/-1 (44 lines); hunks: -311,6 +311,7 @@ def aiter_moe_pads(; -489,6 +490,8 @@ def rocm_aiter_fused_experts(; symbols: aiter_moe_pads, rocm_aiter_fused_experts, prepare_mxfp4_weights, _supports_quant_scheme

```diff
diff -- vllm/models/ergo/amd/moe.py
@@ -0,0 +1,451 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Ergo feed-forward layers: the dense ReLU² MLP and the MoE with a per-expert
+output RMSNorm before the top-k sum, plus a shared expert."""
+from collections.abc import Iterable
+from dataclasses import replace
diff -- vllm/models/ergo/amd/model.py
@@ -0,0 +1,255 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Ergo MoE text model.
+The residual stream stays in fp32 and is rounded to the model dtype only at
+projection inputs. Module names follow the checkpoint.
+"""
diff -- vllm/models/ergo/amd/ops/moe.py
@@ -0,0 +1,157 @@
```

### PR #74750 - [Recipe][ROCm] Ergo MI355X AgentX: amd_kernels routes + monokernel image

- Link: https://github.com/vllm-project/vllm/pull/74750
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Amazon-FMR/Ergo.yaml`; associated commits `578202e8f07d`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +105/-1, 127 patch lines available.

- `recipes/models/Amazon-FMR/Ergo.yaml` modified +105/-1 (106 lines); hunks: -6,7 +6,7 @@ meta:; -417,6 +417,109 @@ presets:

```diff
diff -- recipes/models/Amazon-FMR/Ergo.yaml
@@ -6,7 +6,7 @@ meta:
-  date_updated: 2026-12-11
+  date_updated: 2026-12-15
@@ -417,6 +417,109 @@ presets:
+  mi355x_agentx:
+    label: "AgentX TP8, EP8, amd_kernels + mono"
+    hardware: mi355x
```

### PR #74493 - [ROCm][Ergo] Mono decode megakernel for Ergo on ROCm (--monokernel; by Andy Luo, optimized by Matt Wong)

- Link: https://github.com/vllm-project/vllm/pull/74493
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/ergo/amd/__init__.py`, `tests/models/ergo/amd/mono_reference.py`, `tests/models/ergo/amd/test_mono_host.py`, `tests/models/ergo/amd/test_mono_launch.py`, `tests/models/ergo/amd/test_mono_layers.py` and 35 files; associated commits `822541b737af`
- Generated inventory (not a manual audit): GitHub files API, 40 files, +8963/-7, 9127 patch lines available.

- `vllm/models/ergo/amd/mono/stages/experts.py` added +735/-0 (735 lines); hunks: -0,0 +1,735; symbols: xq_lds_words, y_lds_words, mfma_a4b8, _ld4
- `vllm/models/ergo/amd/mono/layer.py` added +686/-0 (686 lines); hunks: -0,0 +1,686; symbols: LayerBuild, step_tag, scratch_layout, scratch_bytes
- `vllm/models/ergo/amd/mono/runtime.py` added +662/-0 (662 lines); hunks: -0,0 +1,662; symbols: launch_writes_kv, _kv_target, deadline_s, _device_refusals
- `tests/models/ergo/amd/test_mono_launch.py` added +558/-0 (558 lines); hunks: -0,0 +1,558; symbols: checkpoint, _config, _refusals, test_config_accepts_the_checkpoint_at_tep8
- `vllm/models/ergo/amd/mono/stages/boundary.py` added +505/-0 (505 lines); hunks: -0,0 +1,505; symbols: token_passes, f32_of, _pair, _f2
- `vllm/models/ergo/amd/mono/ops.py` added +499/-0 (499 lines); hunks: -0,0 +1,499; symbols: traced, rsrc, ld, st
- `vllm/models/ergo/amd/mono/common/ops.py` added +482/-0 (482 lines); hunks: -0,0 +1,482; symbols: wait_vmem, rsrc, permlane_swap, lane_gather
- `tests/models/ergo/amd/mono_reference.py` added +476/-0 (476 lines); hunks: -0,0 +1,476; symbols: is_local, on_gfx950, engine_config, make_mono

```diff
diff -- vllm/models/ergo/amd/mono/stages/experts.py
@@ -0,0 +1,735 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""This rank's routed experts (EP: whole experts, the union U of its picked
+ones) on the scaled MFMA, MXFP8 activations x MXFP4 weights, with Ergo's
+per-expert output RMSNorm, as amd-kernels' single-rank experts compute them:
+    ug      (|U| x 128 tasks, every CTA): 32 intermediate columns of a slot's
diff -- vllm/models/ergo/amd/mono/layer.py
@@ -0,0 +1,686 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""`ergo_layer`: an Ergo MoE decoder layer from its attention core to the next
+projection's input, one persistent launch a layer and rank (`BLOCKS` x
+`THREADS`, every CTA resident), S <= `MAX_TOKENS` rows:
+    oproj   (all CTAs, 512 x 16 rows): wo, bf16 partial -> every rank's AR1
diff -- vllm/models/ergo/amd/mono/runtime.py
@@ -0,0 +1,662 @@
```

### PR #74768 - [Recipe] Ergo: add GB300 AgentX TP8/EP8 c1 and Dynamo PD presets

- Link: https://github.com/vllm-project/vllm/pull/74768
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Amazon-FMR/Ergo.yaml`; associated commits `33717ad8b784`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +389/-0, 412 patch lines available.

- `recipes/models/Amazon-FMR/Ergo.yaml` modified +389/-0 (389 lines); hunks: -153,15 +153,23 @@ variants:; -294,6 +302,387 @@ presets:

```diff
diff -- recipes/models/Amazon-FMR/Ergo.yaml
@@ -153,15 +153,23 @@ variants:
+  - multi_node_tep
+  - pd_cluster
+  multi_node_tep:
+    mi350x: unsupported
+    mi355x: unsupported
+  pd_cluster:
```

### PR #74450 - [ROCm][Ergo] amd_kernels routes for the Ergo TP8/EP8 serving path (draft)

- Link: https://github.com/vllm-project/vllm/pull/74450
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/ergo/amd/mono_reference.py`, `tests/models/ergo/test_amd_kernels_routes.py`, `tests/models/ergo/test_amd_markov_fp32.py`, `vllm/models/ergo/amd/akr_attention.py`, `vllm/models/ergo/amd/akr_glue.py` and 12 files; associated commits `76c4596a267d`
- Generated inventory (not a manual audit): GitHub files API, 25 files, +3378/-91, 3978 patch lines available.

- `vllm/models/ergo/amd/akr_spec.py` added +790/-0 (790 lines); hunks: -0,0 +1,790; symbols: ErgoShuffledLmHeadMethod, process_weights_after_loading, apply, lm_head_blocker
- `vllm/models/ergo/amd/akr_markov_fp32.py` added +437/-0 (437 lines); hunks: -0,0 +1,437; symbols: _round_kernel, _combine_kernel, _cache_copy_kernel, Fp32ShardedMarkov
- `vllm/models/ergo/amd/akr_attention.py` added +391/-0 (391 lines); hunks: -0,0 +1,391; symbols: _unpacked, _stock_gemm, ErgoAttentionKernels, __init__
- `vllm/models/ergo/amd/ops/moe.py` modified +325/-2 (327 lines); hunks: -1,13 +1,54; -155,3 +196,285 @@ def rocm_aiter_relu2_mxfp4_routes(; symbols: _pack_routes_kernel, rocm_aiter_relu2_mxfp4_routes, ffn_packed_weights, relu2_mlp_format
- `vllm/models/ergo/amd/model.py` modified +265/-22 (287 lines); hunks: -6,12 +6,19; -26,12 +33,26; symbols: ErgoDecoderLayer, __init__, defer_reductions, forward
- `tests/models/ergo/test_amd_kernels_routes.py` added +258/-0 (258 lines); hunks: -0,0 +1,258; symbols: _relu2_mlp_ready, _shared_expert, _dense_weight, test_shared_ffn_follows_the_linears_quantization
- `tests/models/ergo/test_amd_markov_fp32.py` added +219/-0 (219 lines); hunks: -0,0 +1,219; symbols: _MarkovHead, __init__, _DraftModel, compute_draft_logits_local
- `vllm/models/ergo/amd/akr_glue.py` added +182/-0 (182 lines); hunks: -0,0 +1,182; symbols: step_rows, prepared, replicated_vocab_table_enabled, check_package

```diff
diff -- vllm/models/ergo/amd/akr_spec.py
@@ -0,0 +1,790 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Ergo's `amd_kernels` routes for the LM head and the DSpark drafter
+(`kernel_config.amd_kernels`).
+- `ergo_lm_head`: the TP8 lm_head shard GEMM (`gemm.bf16_gemm`, [32768, 8192])
+  in the kernel's load-time layout. The layout is a bit-exact permutation of
diff -- vllm/models/ergo/amd/akr_markov_fp32.py
@@ -0,0 +1,437 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Route `ergo_draft_markov_sharded` for an FP32 draft head: the DSpark Markov
+steps on this rank's vocabulary shard, in Triton.
+Each rank keeps its shard of the base draft logits (no gather) and of
+`markov_w2` (a row view of the replicated weight), adds the bias, stores the
diff -- vllm/models/ergo/amd/akr_attention.py
@@ -0,0 +1,391 @@
```

### PR #74613 - [ROCm][Ergo] Shard the residual stream by token across TP for large forwards

- Link: https://github.com/vllm-project/vllm/pull/74613
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/ergo/amd/test_mono_numerics.py`, `tests/models/ergo/test_amd_moe.py`, `vllm/models/ergo/amd/attention.py`, `vllm/models/ergo/amd/model.py`, `vllm/models/ergo/amd/moe.py`; associated commits `cf781d1c9e53`
- Generated inventory (not a manual audit): GitHub files API, 5 files, +220/-29, 444 patch lines available.

- `vllm/models/ergo/amd/model.py` modified +79/-16 (95 lines); hunks: -12,6 +12,7; -32,6 +33,11; symbols: sequence_parallel_supported, ErgoDecoderLayer, __init__, forward
- `tests/models/ergo/test_amd_moe.py` modified +91/-0 (91 lines); hunks: -16,11 +16,13; -108,3 +110,92 @@ def test_aiter_mxfp4_matches_triton_experts(; symbols: _on_gfx950, test_aiter_mxfp4_matches_triton_experts, _count_reduce_scatters, counted
- `vllm/models/ergo/amd/moe.py` modified +30/-11 (41 lines); hunks: -55,6 +55,7; -116,7 +117,11 @@ def process_weights_after_loading(self) -> None:; symbols: process_weights_after_loading, forward, _shared_partial, _routing
- `vllm/models/ergo/amd/attention.py` modified +13/-2 (15 lines); hunks: -16,6 +16,7; -102,8 +103,18 @@ def __init__(; symbols: __init__, process_weights_after_loading, forward, core
- `tests/models/ergo/amd/test_mono_numerics.py` modified +7/-0 (7 lines); hunks: -40,6 +40,7 @@ def _layer_checks(mono, model, experts, inp, i, s, kv, tag):; -55,6 +56,10 @@ def _layer_checks(mono, model, experts, inp, i, s, kv, tag):; symbols: _layer_checks

```diff
diff -- vllm/models/ergo/amd/model.py
@@ -12,6 +12,7 @@
+from vllm import envs
@@ -32,6 +33,11 @@
+from vllm.models.common.ops.sequence_parallel import (
+    is_sequence_parallel_active,
+    sp_all_gather,
+    sp_shard,
diff -- tests/models/ergo/test_amd_moe.py
@@ -16,11 +16,13 @@
+    _spawned_multi_gpu_test,
+from vllm.sampling_params import SamplingParams
@@ -108,3 +110,92 @@ def test_aiter_mxfp4_matches_triton_experts(
+_reduce_scatters = [0]
+def _count_reduce_scatters(model) -> None:
+    """Counts this worker's `sp_reduce_scatter` calls in Ergo's attention and
diff -- vllm/models/ergo/amd/moe.py
@@ -55,6 +55,7 @@
```

### PR #75090 - [ROCm][Ergo] Fused-EP prefill MoE with MXFP8 replicated shared expert and configurable FP8-KV prefill query limit

- Link: https://github.com/vllm-project/vllm/pull/75090
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/ergo/test_amd_moe.py`, `vllm/models/ergo/amd/akr_attention.py`, `vllm/models/ergo/amd/akr_glue.py`, `vllm/models/ergo/amd/moe.py`, `vllm/models/ergo/amd/ops/moe.py`; associated commits `572c621ebeda`
- Generated inventory (not a manual audit): GitHub files API, 7 files, +653/-13, 830 patch lines available.

- `vllm/models/ergo/amd/ops/moe.py` modified +284/-1 (285 lines); hunks: -13,6 +13,11; -24,18 +29,33; symbols: __call__, AkrFusedEp, __init__, prepare
- `tests/models/ergo/test_amd_moe.py` modified +224/-0 (224 lines); hunks: -5,6 +5,7; -20,6 +21,7; symbols: test_aiter_mxfp4_matches_triton_experts, _dummy_vllm_config, test_fused_ep_prefill_config_gating, _greedy
- `vllm/models/ergo/amd/moe.py` modified +103/-11 (114 lines); hunks: -63,7 +63,9; -72,6 +74,31; symbols: fused_ep_prefill_enabled, fused_ep_shared_mxfp8_enabled, non_expert_linear_quant_config, __init__
- `vllm/models/ergo/amd/akr_attention.py` modified +6/-1 (7 lines); hunks: -80,6 +80,11 @@ def __init__(self, layer: "ErgoAttention", is_local: bool) ->...; -355,7 +360,7 @@ def prefill_attention(; symbols: __init__, prefill_attention
- `vllm/models/ergo/amd/akr_glue.py` modified +1/-0 (1 lines); hunks: -113,6 +113,7 @@ def replicated_vocab_table_enabled() -> bool:; symbols: replicated_vocab_table_enabled

```diff
diff -- vllm/models/ergo/amd/ops/moe.py
@@ -13,6 +13,11 @@
+- `moe_fused_ep`: on token-sharded prefill steps (`VLLM_RESIDUAL_SP_MIN_TOKENS`
+  + `kernel_config.amd_kernels.ergo_fused_ep_prefill`), runs `amd_kernels`
+  fused expert-parallel MoE (`moe.relu2_norm_expert_parallel`, BF16 combine)
+  with replicated shared-expert weights (MXFP8 on CDNA4+ or BF16), removing
+  both the TP all-gather and reduce-scatter around the MoE block.
@@ -24,18 +29,33 @@
diff -- tests/models/ergo/test_amd_moe.py
@@ -5,6 +5,7 @@
+from types import SimpleNamespace
@@ -20,6 +21,7 @@
+from vllm.config.kernel import AmdKernelsConfig
@@ -112,6 +114,65 @@ def test_aiter_mxfp4_matches_triton_experts(
+def _dummy_vllm_config(
+    *,
diff -- vllm/models/ergo/amd/moe.py
@@ -63,7 +63,9 @@
```

### PR #75370 - [Recipe][ROCm] Ergo MI355X AgentX: image 601890f5, sharded prefill options, per-point retune

- Link: https://github.com/vllm-project/vllm/pull/75370
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Amazon-FMR/Ergo.yaml`; associated commits `81d0c4e40c48`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +81/-67, 204 patch lines available.

- `recipes/models/Amazon-FMR/Ergo.yaml` modified +81/-67 (148 lines); hunks: -6,7 +6,7 @@ meta:; -807,14 +807,14 @@ presets:

```diff
diff -- recipes/models/Amazon-FMR/Ergo.yaml
@@ -6,7 +6,7 @@ meta:
-  date_updated: 2026-12-15
+  date_updated: 2026-12-17
@@ -807,14 +807,14 @@ presets:
-    label: "AgentX TP8, EP8, amd_kernels + mono"
+    label: "AgentX TP8, EP8, amd_kernels + mono + sharded prefill"
-    description: "One TP8 + EP8 engine on one 8 x MI355X node with the amd_kernels Ergo routes and the mono decode kernel at every point: dual-batch overlap and six-token DSpark u
```

### PR #75374 - [Recipe][ROCm] Ergo MI355X AgentX: add the one-hour InferenceX results of #5737

- Link: https://github.com/vllm-project/vllm/pull/75374
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Amazon-FMR/Ergo.yaml`; associated commits `ede936476cd0`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +15/-2, 24 patch lines available.

- `recipes/models/Amazon-FMR/Ergo.yaml` modified +15/-2 (17 lines); hunks: -920,8 +920,21 @@ presets:

```diff
diff -- recipes/models/Amazon-FMR/Ergo.yaml
@@ -920,8 +920,21 @@ presets:
-      against the golden 4.28. The one-hour AgentX sweep of the same run was still going when
-      this preset was written; its results are not included here.
+      against the golden 4.28.
+      One-hour AgentX results of the same run (one 8 x MI355X node, a fresh server per point,
+      one run per point, trace set `semianalysis_cc_traces_weka_062126`, throughput with
+      synthetic rejection at the golden acceptance length), next to the previous lane
```

### PR #75407 - [Recipe][ROCm] Pin Ergo MI355X AgentX to the FP32 ReduceScatter image

- Link: https://github.com/vllm-project/vllm/pull/75407
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Amazon-FMR/Ergo.yaml`; associated commits `4097c3df4d64`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +21/-11, 56 patch lines available.

- `recipes/models/Amazon-FMR/Ergo.yaml` modified +21/-11 (32 lines); hunks: -813,8 +813,8 @@ presets:; -881,15 +881,21 @@ presets:

```diff
diff -- recipes/models/Amazon-FMR/Ergo.yaml
@@ -813,8 +813,8 @@ presets:
-    source: { label: "InferenceX #5737", href: "https://github.com/SemiAnalysisAI/InferenceX/pull/5737", key: "ergo-fp4-mi355x-vllm-agentic-dspark-amd-kernels", revision: 1430f742
-    image: "vllm/vllm-openai-rocm:amazon-fmr-ergo-601890f5@sha256:5c17266178636072ba21bd0ff069c58f4793cc26393f962c4be735865c9c7168"
+    source: { label: "InferenceX #5737", href: "https://github.com/SemiAnalysisAI/InferenceX/pull/5737", key: "ergo-fp4-mi355x-vllm-agentic-dspark-amd-kernels", revision: 6297614b
+    image: "vllm/vllm-openai-rocm:amazon-fmr-ergo-92248b2d@sha256:34f36389e563d228eba6ac325eab1d61bb826b55cdd83f60f8e55cd407d0eb3d"
@@ -881,15 +881,21 @@ presets:
-      The image `amazon-fmr-ergo-601890f5` is the vLLM nightly `124544149` (it has the Ergo ROCm
```

### PR #75523 - [Renderer][Entrypoint] Separate RawChatParams from ChatParams

- Link: https://github.com/vllm-project/vllm/pull/75523
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/renderers/ergo.py`; associated commits `8b445af6ffb7`
- Generated inventory (not a manual audit): GitHub files API, 24 files, +254/-141, 878 patch lines available.

- `vllm/renderers/ergo.py` modified +3/-3 (6 lines); hunks: -223,15 +223,15 @@ def _render(; symbols: _render

```diff
diff -- vllm/renderers/ergo.py
@@ -223,15 +223,15 @@ def _render(
-        kwargs = params.chat_template_kwargs or {}
+        kwargs = params.chat_template_kwargs
-                add_generation_prompt=kwargs.get("add_generation_prompt", True),
-                continue_final_message=bool(kwargs.get("continue_final_message")),
+                add_generation_prompt=params.add_generation_prompt,
+                continue_final_message=params.continue_final_message,
```

### PR #74744 - [ROCm][Ergo] Ulysses attention on the token-sharded residual stream

- Link: https://github.com/vllm-project/vllm/pull/74744
- Status/date: merged / 2026-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/ergo/test_amd_moe.py`, `vllm/models/ergo/amd/attention.py`, `vllm/models/ergo/amd/model.py`, `vllm/models/ergo/amd/moe.py`, `vllm/models/ergo/amd/ops/sequence_parallel.py`; associated commits `f943c9472122`
- Generated inventory (not a manual audit): GitHub files API, 5 files, +303/-40, 523 patch lines available.

- `tests/models/ergo/test_amd_moe.py` modified +162/-31 (193 lines); hunks: -4,10 +4,13; -20,7 +23,7; symbols: test_fused_ep_prefill_config_gating, _count_reduce_scatters, counted, _num_reduce_scatters
- `vllm/models/ergo/amd/attention.py` modified +70/-3 (73 lines); hunks: -8,6 +8,11; -16,10 +21,15; symbols: ErgoAttention, __init__, process_weights_after_loading, _gather_ulysses_weights
- `vllm/models/ergo/amd/model.py` modified +34/-1 (35 lines); hunks: -79,6 +79,26 @@ def sequence_parallel_supported(vllm_config: VllmConfig) -> b...; -237,6 +257,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: sequence_parallel_supported, ulysses_prefill_enabled, ErgoDecoderLayer, __init__
- `vllm/models/ergo/amd/ops/sequence_parallel.py` added +31/-0 (31 lines); hunks: -0,0 +1,31; symbols: sp_reduce_scatter_fp32
- `vllm/models/ergo/amd/moe.py` modified +6/-5 (11 lines); hunks: -55,7 +55,7; -70,6 +70,7; symbols: forward, _forward_fused_ep

```diff
diff -- tests/models/ergo/test_amd_moe.py
@@ -4,10 +4,13 @@
+import os
+from functools import partial
+import ray
@@ -20,7 +23,7 @@
-from tests.utils import multi_gpu_marks
+from tests.utils import multi_gpu_marks, multi_process_parallel
diff -- vllm/models/ergo/amd/attention.py
@@ -8,6 +8,11 @@
+from vllm.distributed import (
+    get_tensor_model_parallel_world_size,
+    get_tp_group,
+    tensor_model_parallel_all_gather,
+)
@@ -16,10 +21,15 @@
diff -- vllm/models/ergo/amd/model.py
@@ -79,6 +79,26 @@ def sequence_parallel_supported(vllm_config: VllmConfig) -> bool:
```

### PR #75064 - [ROCm][Ergo] Support MXFP4 experts on gfx1250

- Link: https://github.com/vllm-project/vllm/pull/75064
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/ergo/test_amd_moe.py`, `tests/models/ergo/test_mega_moe.py`, `vllm/models/ergo/amd/moe.py`; associated commits `69117b113bd8`
- Generated inventory (not a manual audit): GitHub files API, 8 files, +373/-19, 592 patch lines available.

- `vllm/model_executor/layers/fused_moe/experts/aiter_mxfp4_w4a8_moe.py` modified +188/-0 (188 lines); hunks: -12,13 +12,16; -317,3 +320,188 @@ def apply(; symbols: apply, AiterTritonMxfp4Mxfp8Experts, prepare_mxfp4_weights, expects_unquantized_inputs
- `tests/models/ergo/test_amd_moe.py` modified +41/-10 (51 lines); hunks: -16,6 +16,7; -30,15 +31,35; symbols: _on_gfx950, _aiter_experts, test_aiter_mxfp4_matches_triton_experts, _dummy_vllm_config
- `vllm/models/ergo/amd/moe.py` modified +10/-4 (14 lines); hunks: -25,6 +25,9; -317,9 +320,9 @@ def __init__(; symbols: __init__, process_weights_after_loading
- `tests/models/ergo/test_mega_moe.py` modified +5/-2 (7 lines); hunks: -243,11 +243,14 @@ def _prompt_logprobs(request_outputs) -> torch.Tensor:; symbols: _prompt_logprobs, _assert_close, _spawned
- `tests/kernels/moe/test_rocm_aiter_moe.py` modified +107/-1 (108 lines); hunks: -35,7 +35,7; -1234,6 +1234,7 @@ def test_aiter_int4_experts_reject_router_weight_on_input():; symbols: test_aiter_int4_experts_reject_router_weight_on_input, test_mxfp4_experts_check_accepts_aiter_deployments, test_aiter_triton_mxfp4_mxfp8_reduce_matches_post_gemm2_hook, run

```diff
diff -- vllm/model_executor/layers/fused_moe/experts/aiter_mxfp4_w4a8_moe.py
@@ -12,13 +12,16 @@
+from vllm.model_executor.layers.fused_moe.moe_output import permuted_moe_output
+    kMxfp8Dynamic,
+    "AiterTritonMxfp4Mxfp8Experts",
@@ -317,3 +320,188 @@ def apply(
+class AiterTritonMxfp4Mxfp8Experts(mk.FusedMoEExpertsModular):
+    """Non-gated ReLU² MXFP4 experts with MXFP8 activations on AITER's
diff -- tests/models/ergo/test_amd_moe.py
@@ -16,6 +16,7 @@
+    MEAN_GAP,
@@ -30,15 +31,35 @@
-def _on_gfx950() -> bool:
-    if not current_platform.is_rocm():
-        return False
-    from vllm.platforms.rocm import on_gfx950
diff -- vllm/models/ergo/amd/moe.py
@@ -25,6 +25,9 @@
```

### PR #75135 - [Spec Decode][ROCm][Ergo] Keep the sharded DSpark Markov route under batch-sharded sampling

- Link: https://github.com/vllm-project/vllm/pull/75135
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/ergo/test_amd_markov_fp32.py`, `vllm/models/ergo/amd/akr_markov_fp32.py`, `vllm/models/ergo/amd/akr_spec.py`; associated commits `804e731a41b1`
- Generated inventory (not a manual audit): GitHub files API, 6 files, +229/-63, 492 patch lines available.

- `tests/models/ergo/test_amd_markov_fp32.py` modified +118/-11 (129 lines); hunks: -12,6 +12,9; -32,6 +35,9; symbols: _MarkovHead, compute_draft_logits_local, _speculator
- `vllm/models/ergo/amd/akr_markov_fp32.py` modified +63/-23 (86 lines); hunks: -12,7 +12,9; -28,6 +30,7; symbols: Fp32ShardedMarkov, __init__, warm_up, poll_health
- `vllm/models/ergo/amd/akr_spec.py` modified +16/-14 (30 lines); hunks: -14,8 +14,8; -193,9 +193,12 @@ def initialize_kv_cache(self, kv_cache_config, block_tables...; symbols: initialize_kv_cache, compute_sample_logits, postprocess_state, poll_drafters

```diff
diff -- tests/models/ergo/test_amd_markov_fp32.py
@@ -12,6 +12,9 @@
+- With a batch-sharded cache (batch-sharded sampling) each rank caches the
+  call's full rows of the requests it verifies, bit for bit, and writes no
+  other row; its drafts are the replicated cache's but for rare rounding flips.
@@ -32,6 +35,9 @@
+# batch-sharded layout: several cache rows per rank, ragged batches
+SHARDED_MAX_ROWS = 24
diff -- vllm/models/ergo/amd/akr_markov_fp32.py
@@ -12,7 +12,9 @@
-draft-logits cache, so every verify sampler reads it unchanged.
+draft-logits cache, so every verify sampler reads it unchanged. Under
+batch-sharded sampling an all-to-all instead gives each rank the full rows of
+the requests it verifies, for its rows of the batch-sharded cache.
@@ -28,6 +30,7 @@
+from vllm.v1.worker.gpu.sample.batch_shard import all_to_all_vocab_shards
diff -- vllm/models/ergo/amd/akr_spec.py
@@ -14,8 +14,8 @@
```

### PR #74387 - [Model][Quantization] Support ModelOpt NVFP4 routed experts in Ergo

- Link: https://github.com/vllm-project/vllm/pull/74387
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/ergo/nvidia/test_moe.py`, `vllm/models/ergo/nvidia/moe.py`; associated commits `2032284837e3`
- Generated inventory (not a manual audit): GitHub files API, 6 files, +196/-22, 361 patch lines available.

- `vllm/models/ergo/nvidia/moe.py` modified +58/-9 (67 lines); hunks: -5,6 +5,7; -33,6 +34,10; symbols: _nvfp4_expert_rows, non_expert_linear_quant_config, __init__, load_weights
- `tests/models/ergo/nvidia/test_moe.py` added +38/-0 (38 lines); hunks: -0,0 +1,38; symbols: test_nvfp4_invalid_slab, test_nvfp4_slab
- `vllm/model_executor/layers/fused_moe/experts/trtllm_nvfp4_moe.py` modified +17/-12 (29 lines); hunks: -421,18 +421,7 @@ def _invoke_kernel(; -441,6 +430,10 @@ def _invoke_kernel(; symbols: _invoke_kernel, apply, TrtLlmNvFp4ExpertsMonolithic, supports_partial_expert_execution
- `tests/kernels/moe/test_trtllm_nvfp4_moe.py` modified +79/-0 (79 lines); hunks: -37,6 +37,7; -319,6 +320,84 @@ def test_trtllm_fp4_moe_no_graph(; symbols: test_trtllm_fp4_moe_no_graph, capture, run_mono, new_replay

```diff
diff -- vllm/models/ergo/nvidia/moe.py
@@ -5,6 +5,7 @@
+import regex as re
@@ -33,6 +34,10 @@
+from vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe import (
+    TrtLlmNvFp4ExpertsBase,
+    TrtLlmNvFp4ExpertsMonolithic,
+)
diff -- tests/models/ergo/nvidia/test_moe.py
@@ -0,0 +1,38 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import pytest
+import torch
+import tests.kernels.moe.test_moe_weight_loading_padded as loading
+from vllm.models.ergo.nvidia.moe import _nvfp4_expert_rows
diff -- vllm/model_executor/layers/fused_moe/experts/trtllm_nvfp4_moe.py
@@ -421,18 +421,7 @@ def _invoke_kernel(
```

### PR #74510 - [Model] Support compressed-tensors Ergo checkpoints (RedHatAI/Ergo-NVFP4)

- Link: https://github.com/vllm-project/vllm/pull/74510
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/ergo/test_compressed_tensors_naming.py`, `tests/models/ergo/test_compressed_tensors_nvfp4.py`, `vllm/models/ergo/nvidia/moe.py`; associated commits `0122acd15e07`
- Generated inventory (not a manual audit): GitHub files API, 5 files, +227/-17, 290 patch lines available.

- `tests/models/ergo/test_compressed_tensors_naming.py` added +132/-0 (132 lines); hunks: -0,0 +1,132; symbols: test_compressed_tensors_weight_names_are_mapped, test_compressed_tensors_config_targets_resolve_schemes
- `tests/models/ergo/test_compressed_tensors_nvfp4.py` added +69/-0 (69 lines); hunks: -0,0 +1,69; symbols: _check_quant_methods, test_ergo_nvfp4_checkpoint_scores_memorized_line
- `vllm/models/ergo/nvidia/moe.py` modified +8/-17 (25 lines); hunks: -49,10 +49,7; -244,14 +241,10 @@ def __init__(; symbols: __init__, load_weights

```diff
diff -- tests/models/ergo/test_compressed_tensors_naming.py
@@ -0,0 +1,132 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""The compressed-tensors Ergo checkpoint naming contract.
+`RedHatAI/Ergo-NVFP4` quantizes with this implementation's module names, so
+its tensors and config targets match without any mapper rules - the BF16
+checkpoints' bare `shared_up_proj` names keep mapping through the
diff -- tests/models/ergo/test_compressed_tensors_nvfp4.py
@@ -0,0 +1,69 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Serves a compressed-tensors Ergo checkpoint with NVFP4 routed experts.
+`inference-optimization/Ergo-9B-A7B-small-NVFP4-FP8` is the 4-layer,
+16-expert toy sibling of `RedHatAI/Ergo-NVFP4`: NVFP4 W4A4 stacked routed
+experts, FP8-block W8A8 attention and shared experts, BF16 remainder. Both
diff -- vllm/models/ergo/nvidia/moe.py
@@ -49,10 +49,7 @@
```

### PR #71315 - [ROCm][Model] Ergo on MI300X: Model enablement and Recipe

- Link: https://github.com/vllm-project/vllm/pull/71315
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Amazon-FMR/Ergo.yaml`, `vllm/models/ergo/amd/moe.py`; associated commits `2be08ef7d65a`
- Generated inventory (not a manual audit): GitHub files API, 6 files, +827/-7, 950 patch lines available.

- `vllm/model_executor/layers/fused_moe/experts/aiter_mxfp4_w4a16_moe.py` modified +215/-0 (215 lines); hunks: -15,13 +15,23; -665,3 +675,208 @@ def apply(; symbols: apply, AiterW4A16Experts, prepare_mxfp4_weights, __init__
- `recipes/models/Amazon-FMR/Ergo.yaml` modified +56/-3 (59 lines); hunks: -19,15 +19,19 @@ meta:; -81,6 +85,8 @@ variants:
- `vllm/models/ergo/amd/moe.py` modified +10/-4 (14 lines); hunks: -28,6 +28,9; -487,10 +490,13 @@ def process_weights_after_loading(self) -> None:; symbols: process_weights_after_loading
- `tests/kernels/moe/test_ocp_mx_moe.py` modified +532/-0 (532 lines); hunks: -4528,6 +4528,538 @@ def run(ids=topk_ids_t):; symbols: run, enable_rocm_aiter, test_aiter_w4a16_experts_selected_only_for_non_gated_relu2, test_aiter_w4a16_experts_load_the_checkpoint_layout

```diff
diff -- vllm/model_executor/layers/fused_moe/experts/aiter_mxfp4_w4a16_moe.py
@@ -15,13 +15,23 @@
+from vllm.model_executor.layers.fused_moe.moe_output import permuted_moe_output
+from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
+    TopKWeightAndReduceNoOP,
+)
+from vllm.model_executor.layers.fused_moe.utils import _resize_cache
+from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
diff -- recipes/models/Amazon-FMR/Ergo.yaml
@@ -19,15 +19,19 @@ meta:
+    mi300x: verified
+    mi325x: supported
-  docker_image: "vllm/vllm-openai:amazon-fmr-ergo"
+  docker_image:
+    nvidia: "vllm/vllm-openai:amazon-fmr-ergo"
+    amd: "vllm/vllm-openai-rocm:nightly"
diff -- vllm/models/ergo/amd/moe.py
@@ -28,6 +28,9 @@
```

### PR #75736 - [Bugfix][Parser] Prevent the Ergo tool grammar from masking a second ` `

- Link: https://github.com/vllm-project/vllm/pull/75736
- Status/date: merged / 2026-12-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/tool_parsers/ergo_engine_tool_parser.py`; associated commits `492aa8a82698`
- Generated inventory (not a manual audit): GitHub files API, 7 files, +74/-24, 245 patch lines available.

- `vllm/tool_parsers/ergo_engine_tool_parser.py` modified +14/-4 (18 lines); hunks: -7,7 +7,12; -31,8 +36,8 @@ def get_structural_tag(; symbols: get_structural_tag

```diff
diff -- vllm/tool_parsers/ergo_engine_tool_parser.py
@@ -7,7 +7,12 @@
-from vllm.tokenizers.ergo import FUNCTION_END, FUNCTION_START, INTERACTION_END
+from vllm.tokenizers.ergo import (
+    FUNCTION_END,
+    FUNCTION_START,
+    INTERACTION_END,
+    REASONING_END,
```

### PR #76939 - [Recipe] Ergo: add the RedHatAI/Ergo-NVFP4 checkpoint

- Link: https://github.com/vllm-project/vllm/pull/76939
- Status/date: merged / 2026-12-22
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Amazon-FMR/Ergo.yaml`; associated commits `cacde44f53e5`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +34/-3, 70 patch lines available.

- `recipes/models/Amazon-FMR/Ergo.yaml` modified +34/-3 (37 lines); hunks: -6,7 +6,7 @@ meta:; -118,6 +118,24 @@ variants:

```diff
diff -- recipes/models/Amazon-FMR/Ergo.yaml
@@ -6,7 +6,7 @@ meta:
-  date_updated: 2026-12-17
+  date_updated: 2026-12-22
@@ -118,6 +118,24 @@ variants:
+  nvfp4:
+    model_id: "RedHatAI/Ergo-NVFP4"
+    precision: nvfp4
```

### PR #77071 - [1/3][Bugfix][Blackwell] Propagate TMEM base and harden tcgen05 lifecycle across _tcgen05 callers

- Link: https://github.com/vllm-project/vllm/pull/77071
- Status/date: merged / 2026-12-23
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/ergo/nvidia/specialized_decode/global_attention.py`; associated commits `13578d6abb46`
- Generated inventory (not a manual audit): GitHub files API, 10 files, +257/-75, 827 patch lines available.

- `vllm/models/ergo/nvidia/specialized_decode/global_attention.py` modified +2/-2 (4 lines); hunks: -298,7 +298,7 @@ def main_kernel(; -319,7 +319,7 @@ def main_kernel(; symbols: main_kernel

```diff
diff -- vllm/models/ergo/nvidia/specialized_decode/global_attention.py
@@ -298,7 +298,7 @@ def main_kernel(
-            tcgen05.alloc(s_tmem_base.iterator)
+            tcgen05.alloc(s_tmem_base.iterator, 512)
@@ -319,7 +319,7 @@ def main_kernel(
-            tcgen05.dealloc()
+            tcgen05.dealloc(tbase, 512)
```

### PR #75300 - [Perf][Model] Ergo: don't copy the tokenizer vocabulary on every get_vocab() call

- Link: https://github.com/vllm-project/vllm/pull/75300
- Status/date: merged / 2026-12-25
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/tokenizers/ergo.py`; associated commits `f292bb375b92`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +12/-2, 39 patch lines available.

- `tests/tokenizers_/test_ergo.py` modified +7/-0 (7 lines); hunks: -87,3 +87,10 @@ def test_xgrammar_vocabulary_stops_on_turn_end(tokenizer):; symbols: test_xgrammar_vocabulary_stops_on_turn_end, test_get_vocab_is_not_copied_per_call
- `vllm/tokenizers/ergo.py` modified +5/-2 (7 lines); hunks: -79,6 +79,7 @@ def __init__(self, model_file: str, truncation_side: str = "le...; -121,7 +122,7 @@ def max_token_id(self) -> int:; symbols: __init__, _is_control_piece, max_token_id, max_chars_per_token

```diff
diff -- tests/tokenizers_/test_ergo.py
@@ -87,3 +87,10 @@ def test_xgrammar_vocabulary_stops_on_turn_end(tokenizer):
+def test_get_vocab_is_not_copied_per_call(tokenizer):
+    """Parsers call `get_vocab()` on every request."""
+    vocab = tokenizer.get_vocab()
+    assert tokenizer.get_vocab() is vocab
+    assert tokenizer.max_chars_per_token == max(len(piece) for piece in vocab)
diff -- vllm/tokenizers/ergo.py
@@ -79,6 +79,7 @@ def __init__(self, model_file: str, truncation_side: str = "left") -> None:
+        self._max_chars_per_token = max(len(piece) for piece in self._pieces)
@@ -121,7 +122,7 @@ def max_token_id(self) -> int:
-        return max(len(piece) for piece in self._pieces)
+        return self._max_chars_per_token
@@ -131,7 +132,9 @@ def __len__(self) -> int:
-        return dict(self._vocab)
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
