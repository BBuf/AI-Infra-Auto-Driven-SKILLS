# TensorRT-LLM Nemotron Super Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/source/deployment-guide/deployment-guide-for-nemotron-3-on-trtllm.md` | [#14964](https://github.com/NVIDIA/TensorRT-LLM/pull/14964), [#20525](https://github.com/NVIDIA/TensorRT-LLM/pull/20525) |
| `examples/configs/curated/nemotron-3-super-throughput.yaml` | [#12129](https://github.com/NVIDIA/TensorRT-LLM/pull/12129) |
| `examples/configs/curated/nemotron-3-ultra-throughput.yaml` | [#14964](https://github.com/NVIDIA/TensorRT-LLM/pull/14964) |
| `examples/configs/curated/nemotron-super-marlin.yaml` | no retained PR matched this path |
| `examples/models/core/nemotron/README_nano-v2-vl.md` | no retained PR matched this path |
| `examples/models/core/nemotron/README_nemotron_super_v3.md` | [#12129](https://github.com/NVIDIA/TensorRT-LLM/pull/12129), [#12215](https://github.com/NVIDIA/TensorRT-LLM/pull/12215), [#14964](https://github.com/NVIDIA/TensorRT-LLM/pull/14964) |
| `examples/models/core/nemotron_nas/README.md` | [#3632](https://github.com/NVIDIA/TensorRT-LLM/pull/3632) |
| `tensorrt_llm/_torch/configs/nemotron_h.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/configs/nemotron_shortcut.py` | [#22978](https://github.com/NVIDIA/TensorRT-LLM/pull/22978) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/__init__.py` | [#22978](https://github.com/NVIDIA/TensorRT-LLM/pull/22978) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/archs.py` | [#23484](https://github.com/NVIDIA/TensorRT-LLM/pull/23484), [#23738](https://github.com/NVIDIA/TensorRT-LLM/pull/23738) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/attention_metadata.py` | [#22978](https://github.com/NVIDIA/TensorRT-LLM/pull/22978) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/bf16__sm_10x__default/__init__.py` | [#23738](https://github.com/NVIDIA/TensorRT-LLM/pull/23738) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/bf16__sm_10x__default/modeling.py` | [#23738](https://github.com/NVIDIA/TensorRT-LLM/pull/23738) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/bf16__sm_10x__default/multimodal.py` | [#23738](https://github.com/NVIDIA/TensorRT-LLM/pull/23738), [#24193](https://github.com/NVIDIA/TensorRT-LLM/pull/24193) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/bf16__sm_10x__default/weights.py` | [#23738](https://github.com/NVIDIA/TensorRT-LLM/pull/23738) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/bf16__sm_90__default/__init__.py` | [#23484](https://github.com/NVIDIA/TensorRT-LLM/pull/23484) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/bf16__sm_90__default/modeling.py` | [#23484](https://github.com/NVIDIA/TensorRT-LLM/pull/23484) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/bf16__sm_90__default/multimodal.py` | [#23484](https://github.com/NVIDIA/TensorRT-LLM/pull/23484) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/bf16__sm_90__default/weights.py` | [#23484](https://github.com/NVIDIA/TensorRT-LLM/pull/23484) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/decoder.py` | [#22978](https://github.com/NVIDIA/TensorRT-LLM/pull/22978), [#23482](https://github.com/NVIDIA/TensorRT-LLM/pull/23482), [#23484](https://github.com/NVIDIA/TensorRT-LLM/pull/23484), [#23730](https://github.com/NVIDIA/TensorRT-LLM/pull/23730), [#23738](https://github.com/NVIDIA/TensorRT-LLM/pull/23738), [#23857](https://github.com/NVIDIA/TensorRT-LLM/pull/23857), [#24017](https://github.com/NVIDIA/TensorRT-LLM/pull/24017), [#24193](https://github.com/NVIDIA/TensorRT-LLM/pull/24193) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/deployment.py` | [#22978](https://github.com/NVIDIA/TensorRT-LLM/pull/22978) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/expert_placement.py` | [#22978](https://github.com/NVIDIA/TensorRT-LLM/pull/22978), [#23484](https://github.com/NVIDIA/TensorRT-LLM/pull/23484), [#23730](https://github.com/NVIDIA/TensorRT-LLM/pull/23730) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/gdp.py` | [#22978](https://github.com/NVIDIA/TensorRT-LLM/pull/22978) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/gdp_replay.py` | [#24013](https://github.com/NVIDIA/TensorRT-LLM/pull/24013) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/indexer.py` | [#22978](https://github.com/NVIDIA/TensorRT-LLM/pull/22978), [#23484](https://github.com/NVIDIA/TensorRT-LLM/pull/23484) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/input_processor.py` | [#22978](https://github.com/NVIDIA/TensorRT-LLM/pull/22978) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/__init__.py` | [#22978](https://github.com/NVIDIA/TensorRT-LLM/pull/22978) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/attention/__init__.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/attention/_nvfp4_kv.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/attention/index_nvfp4.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/attention/index_nvfp4_tcgen05.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/attention/index_split_lamport.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/attention/index_union.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/attention/sparse_context_attention.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/attention/union_sparse_attention.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/comm/__init__.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/comm/dep_lamport.py` | no retained PR matched this path |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/dense/__init__.py` | [#24010](https://github.com/NVIDIA/TensorRT-LLM/pull/24010) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/dense/act_quant.py` | [#24010](https://github.com/NVIDIA/TensorRT-LLM/pull/24010) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/dense/aten_reduce.py` | [#24010](https://github.com/NVIDIA/TensorRT-LLM/pull/24010) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/dense/clamped_relu2.py` | [#24010](https://github.com/NVIDIA/TensorRT-LLM/pull/24010) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/dense/mtp_eh_norm.py` | [#24016](https://github.com/NVIDIA/TensorRT-LLM/pull/24016), [#24419](https://github.com/NVIDIA/TensorRT-LLM/pull/24419) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/dense/ptx_math.py` | [#24010](https://github.com/NVIDIA/TensorRT-LLM/pull/24010) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/dense/rms_norm.py` | [#24010](https://github.com/NVIDIA/TensorRT-LLM/pull/24010) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/dense/wide_residual.py` | [#24010](https://github.com/NVIDIA/TensorRT-LLM/pull/24010) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/gemm/__init__.py` | [#24010](https://github.com/NVIDIA/TensorRT-LLM/pull/24010) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/gemm/fp8_merged.py` | [#24010](https://github.com/NVIDIA/TensorRT-LLM/pull/24010) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/gemm/nvfp4_low_m.py` | [#24010](https://github.com/NVIDIA/TensorRT-LLM/pull/24010) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/moe/__init__.py` | [#24011](https://github.com/NVIDIA/TensorRT-LLM/pull/24011) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/moe/router.py` | [#24011](https://github.com/NVIDIA/TensorRT-LLM/pull/24011) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/moe/routing_tail.py` | [#24011](https://github.com/NVIDIA/TensorRT-LLM/pull/24011) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/moe/small_m_experts.py` | [#24011](https://github.com/NVIDIA/TensorRT-LLM/pull/24011) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/ssm/__init__.py` | [#22978](https://github.com/NVIDIA/TensorRT-LLM/pull/22978) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/ssm/gdp_chunked.py` | [#24013](https://github.com/NVIDIA/TensorRT-LLM/pull/24013) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/ssm/gdp_conv_prefill.py` | [#24013](https://github.com/NVIDIA/TensorRT-LLM/pull/24013) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/ssm/gdp_decode.py` | [#22978](https://github.com/NVIDIA/TensorRT-LLM/pull/22978) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/ssm/gdp_norm.py` | [#24013](https://github.com/NVIDIA/TensorRT-LLM/pull/24013) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/ssm/gdp_recurrent.py` | [#24013](https://github.com/NVIDIA/TensorRT-LLM/pull/24013) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/lora.py` | [#22978](https://github.com/NVIDIA/TensorRT-LLM/pull/22978) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/manifest.py` | [#22978](https://github.com/NVIDIA/TensorRT-LLM/pull/22978), [#23484](https://github.com/NVIDIA/TensorRT-LLM/pull/23484) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/moe.py` | [#22978](https://github.com/NVIDIA/TensorRT-LLM/pull/22978), [#23484](https://github.com/NVIDIA/TensorRT-LLM/pull/23484) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/mtp.py` | [#22978](https://github.com/NVIDIA/TensorRT-LLM/pull/22978), [#23730](https://github.com/NVIDIA/TensorRT-LLM/pull/23730), [#23738](https://github.com/NVIDIA/TensorRT-LLM/pull/23738) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/multimodal.py` | [#22978](https://github.com/NVIDIA/TensorRT-LLM/pull/22978), [#23484](https://github.com/NVIDIA/TensorRT-LLM/pull/23484), [#23730](https://github.com/NVIDIA/TensorRT-LLM/pull/23730), [#24193](https://github.com/NVIDIA/TensorRT-LLM/pull/24193) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/mxfp8__sm_10x__default/__init__.py` | [#22978](https://github.com/NVIDIA/TensorRT-LLM/pull/22978) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/mxfp8__sm_10x__default/modeling.py` | [#22978](https://github.com/NVIDIA/TensorRT-LLM/pull/22978) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/mxfp8__sm_10x__default/multimodal.py` | [#22978](https://github.com/NVIDIA/TensorRT-LLM/pull/22978), [#24193](https://github.com/NVIDIA/TensorRT-LLM/pull/24193) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/mxfp8__sm_10x__default/ops.py` | [#22978](https://github.com/NVIDIA/TensorRT-LLM/pull/22978) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/mxfp8__sm_10x__default/weights.py` | [#22978](https://github.com/NVIDIA/TensorRT-LLM/pull/22978), [#23730](https://github.com/NVIDIA/TensorRT-LLM/pull/23730) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/mxfp8__sm_90__default/__init__.py` | [#23484](https://github.com/NVIDIA/TensorRT-LLM/pull/23484) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/mxfp8__sm_90__default/modeling.py` | [#23484](https://github.com/NVIDIA/TensorRT-LLM/pull/23484) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/mxfp8__sm_90__default/multimodal.py` | [#23484](https://github.com/NVIDIA/TensorRT-LLM/pull/23484) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/mxfp8__sm_90__default/ops.py` | [#23484](https://github.com/NVIDIA/TensorRT-LLM/pull/23484) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/mxfp8__sm_90__default/weights.py` | [#23484](https://github.com/NVIDIA/TensorRT-LLM/pull/23484) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/nvfp4__sm_10x__default/__init__.py` | [#22978](https://github.com/NVIDIA/TensorRT-LLM/pull/22978) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/nvfp4__sm_10x__default/modeling.py` | [#22978](https://github.com/NVIDIA/TensorRT-LLM/pull/22978), [#23738](https://github.com/NVIDIA/TensorRT-LLM/pull/23738), [#23857](https://github.com/NVIDIA/TensorRT-LLM/pull/23857) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/nvfp4__sm_10x__default/multimodal.py` | [#22978](https://github.com/NVIDIA/TensorRT-LLM/pull/22978), [#24193](https://github.com/NVIDIA/TensorRT-LLM/pull/24193) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/nvfp4__sm_10x__default/ops.py` | [#22978](https://github.com/NVIDIA/TensorRT-LLM/pull/22978), [#23857](https://github.com/NVIDIA/TensorRT-LLM/pull/23857) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/nvfp4__sm_10x__default/weights.py` | [#22978](https://github.com/NVIDIA/TensorRT-LLM/pull/22978), [#23730](https://github.com/NVIDIA/TensorRT-LLM/pull/23730), [#23857](https://github.com/NVIDIA/TensorRT-LLM/pull/23857) |
| `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/nvfp4__sm_90__default/__init__.py` | [#23484](https://github.com/NVIDIA/TensorRT-LLM/pull/23484) |
| ... | 181 more files omitted from table; all were used for git tracing. |

## PR Coverage Summary

- Git timeline checked through [84054dc4b464](https://github.com/NVIDIA/TensorRT-LLM/commit/84054dc4b4645ac7d09c4ea57cfccab2ccbe209f) on 2026-12-26
- Git-traced PRs: 77
- Extra PRs preserved from existing docs: 6
- Total PRs in this document: 83
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2025-04-10 | [#3447](https://github.com/NVIDIA/TensorRT-LLM/pull/3447) | merged | chore: Rename nvsmall to nemotron nas | `tensorrt_llm/_torch/models/modeling_nemotron_nas.py`, `tests/unittest/_torch/modeling/test_modeling_nemotron_nas.py` |
| 2025-04-16 | [#3430](https://github.com/NVIDIA/TensorRT-LLM/pull/3430) | merged | feat: Nemotron-H model support | `tensorrt_llm/_torch/models/modeling_nemotron_h.py`, `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` |
| 2025-04-17 | [#3646](https://github.com/NVIDIA/TensorRT-LLM/pull/3646) | merged | Fix rotary_emb param in NemotronH attention | `tensorrt_llm/_torch/models/modeling_nemotron_h.py` |
| 2025-04-20 | [#3632](https://github.com/NVIDIA/TensorRT-LLM/pull/3632) | merged | Update Nemotron Super and Ultra in Supported Models and add an example | `examples/models/core/nemotron_nas/README.md`, `examples/pytorch/README.md` |
| 2025-05-18 | [#4180](https://github.com/NVIDIA/TensorRT-LLM/pull/4180) | merged | add changes for fp8, nemotron-nas, API | `tensorrt_llm/_torch/models/modeling_nemotron_nas.py` |
| 2025-05-20 | [#4444](https://github.com/NVIDIA/TensorRT-LLM/pull/4444) | merged | [TRTLLM-5085][fix] Nemotron H correctness test | `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` |
| 2025-06-01 | [#4494](https://github.com/NVIDIA/TensorRT-LLM/pull/4494) | merged | [TRTLLM-4783][feat] Mamba2 kernel updates for Nemotron-H | `tensorrt_llm/_torch/models/modeling_nemotron_h.py` |
| 2025-06-10 | [#4954](https://github.com/NVIDIA/TensorRT-LLM/pull/4954) | merged | [nvbug 5325284][fix] Increase Nemotron-H warmup request robustness | `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`, `tensorrt_llm/_torch/modules/mamba/mamba2_mixer.py`, `tensorrt_llm/_torch/pyexecutor/resource_manager.py` |
| 2025-06-12 | [#5097](https://github.com/NVIDIA/TensorRT-LLM/pull/5097) | merged | [test] Use LLM API for Nemotron-H correctness test | `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` |
| 2025-06-15 | [#5202](https://github.com/NVIDIA/TensorRT-LLM/pull/5202) | merged | [fix][test] Speedup Nemotron NAS unittests | `tests/unittest/_torch/modeling/test_modeling_nemotron_nas.py` |
| 2025-06-29 | [#4906](https://github.com/NVIDIA/TensorRT-LLM/pull/4906) | merged | feat: Add support for YARN in NemotronNAS models | `tensorrt_llm/_torch/models/modeling_nemotron_nas.py` |
| 2025-07-03 | [#5646](https://github.com/NVIDIA/TensorRT-LLM/pull/5646) | merged | [TRTLLM-4923][feat] Enable CUDA graphs for Nemotron-H | `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`, `tensorrt_llm/_torch/modules/mamba/mamba2_mixer.py`, `tensorrt_llm/_torch/pyexecutor/resource_manager.py` |
| 2025-07-30 | [#6455](https://github.com/NVIDIA/TensorRT-LLM/pull/6455) | merged | [Perf]: Add residual, norm for nemotron_nas models | `tensorrt_llm/_torch/models/modeling_nemotron_nas.py` |
| 2025-07-31 | [#6485](https://github.com/NVIDIA/TensorRT-LLM/pull/6485) | merged | [https://nvbugs/5404046][fix] Fix Nemotron-H flaky CUDA graph / overlap scheduler test | `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` |
| 2025-08-13 | [#6866](https://github.com/NVIDIA/TensorRT-LLM/pull/6866) | merged | [None][feat] Support running heterogeneous model execution for Nemotron-H | `tensorrt_llm/_torch/models/modeling_nemotron_h.py` |
| 2025-08-19 | [#6996](https://github.com/NVIDIA/TensorRT-LLM/pull/6996) | merged | [https://nvbugs/5458874][fix] Fix Nemotron-H flaky CUDA graph / overlap scheduler test | `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` |
| 2025-08-22 | [#6334](https://github.com/NVIDIA/TensorRT-LLM/pull/6334) | merged | [TRTLLM-4921][feat] Enable chunked prefill for Nemotron-H | `tensorrt_llm/_torch/models/modeling_nemotron_h.py`, `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` |
| 2025-09-09 | [#7589](https://github.com/NVIDIA/TensorRT-LLM/pull/7589) | merged | [None][fix] enable NvFP4/FP8 quantization for Nemotron-H architecture | `tensorrt_llm/_torch/models/modeling_nemotron_h.py`, `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` |
| 2025-10-28 | [#8697](https://github.com/NVIDIA/TensorRT-LLM/pull/8697) | merged | [None][fix] Properly raise error for nemotron H models | `tensorrt_llm/_torch/models/modeling_nemotron_h.py` |
| 2025-11-19 | [#8985](https://github.com/NVIDIA/TensorRT-LLM/pull/8985) | merged | [None][feat] add specdec to nemotron nas | `tensorrt_llm/_torch/models/modeling_nemotron_nas.py` |
| 2025-12-18 | [#9993](https://github.com/NVIDIA/TensorRT-LLM/pull/9993) | merged | [https://nvbugs/5721644][fix] Update tests for nemotron_h | `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` |
| 2025-12-26 | [#10118](https://github.com/NVIDIA/TensorRT-LLM/pull/10118) | merged | [None][feat] Support multi-gpu running for nemotron-v3-nano and super | `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_nemotron_h.py` |
| 2026-01-13 | [#10347](https://github.com/NVIDIA/TensorRT-LLM/pull/10347) | merged | [TRTLLM-10060][feat] Enable attention dp for Nemotron Super v3. | `tensorrt_llm/_torch/models/modeling_nemotron_h.py`, `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` |
| 2026-01-26 | [#10754](https://github.com/NVIDIA/TensorRT-LLM/pull/10754) | merged | [TRTLLM-10062][feat] Enable MTP for Nemotron Super | `tensorrt_llm/_torch/models/modeling_nemotron_h.py`, `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` |
| 2026-02-02 | [#11131](https://github.com/NVIDIA/TensorRT-LLM/pull/11131) | merged | [None][feat] Nemotron H: Eagle3 support | `tensorrt_llm/_torch/models/modeling_nemotron_h.py` |
| 2026-02-11 | [#11406](https://github.com/NVIDIA/TensorRT-LLM/pull/11406) | merged | [None][chore] Merge residual+hidden into layer norm at the end of each NemotronH MTP, and remove a % operation | `tensorrt_llm/_torch/models/modeling_nemotron_h.py` |
| 2026-02-12 | [#11273](https://github.com/NVIDIA/TensorRT-LLM/pull/11273) | merged | [None][feat] Optimize super-v3 nvfp4 for better perf | `tensorrt_llm/_torch/models/modeling_nemotron_h.py` |
| 2026-02-13 | [#11405](https://github.com/NVIDIA/TensorRT-LLM/pull/11405) | merged | [TRTLLM-10329][feat] Fix weight loading for Nemotron 3 models on DGX Spark | `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` |
| 2026-02-23 | [#11601](https://github.com/NVIDIA/TensorRT-LLM/pull/11601) | merged | [None][fix] Nemotron H fp4 and MTP | `tensorrt_llm/_torch/models/modeling_nemotron_h.py`, `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` |
| 2026-03-05 | [#11807](https://github.com/NVIDIA/TensorRT-LLM/pull/11807) | merged | [None][fix] Fix nemotron super MTP crash on SM90 | `tensorrt_llm/_torch/models/modeling_nemotron_h.py` |
| 2026-03-11 | [#11972](https://github.com/NVIDIA/TensorRT-LLM/pull/11972) | merged | [None][feat] Mamba optimization and mixed quantization support for nemotron-h | `tensorrt_llm/_torch/models/modeling_nemotron_h.py` |
| 2026-03-12 | [#12129](https://github.com/NVIDIA/TensorRT-LLM/pull/12129) | merged | [TRTLLM-10244][doc] Add deployment guide for Nemotron 3 Super | `examples/models/core/nemotron/README_nemotron_super_v3.md`, `examples/configs/curated/nemotron-3-super-throughput.yaml` |
| 2026-03-17 | [#12215](https://github.com/NVIDIA/TensorRT-LLM/pull/12215) | merged | [None][docs] Update nemotron 3 super deployment to include tool calling and reasoning parser | `examples/models/core/nemotron/README_nemotron_super_v3.md` |
| 2026-03-24 | [#12410](https://github.com/NVIDIA/TensorRT-LLM/pull/12410) | merged | [None][feat] Fuse all_reduce with norm for nemotron_h models | `tensorrt_llm/_torch/models/modeling_nemotron_h.py` |
| 2026-04-02 | [#12154](https://github.com/NVIDIA/TensorRT-LLM/pull/12154) | merged | [TRTLLM-10232][feat] Support LoRA adapter for nemotron-h models | `tensorrt_llm/_torch/models/modeling_nemotron_h.py`, `tests/unittest/_torch/modules/tests_lora_modules/test_nemotron_h_lora_sanity.py` |
| 2026-04-05 | [#12620](https://github.com/NVIDIA/TensorRT-LLM/pull/12620) | merged | [None][fix] Update codes to support nemotron-h corner cases | `tensorrt_llm/_torch/models/modeling_nemotron_h.py` |
| 2026-04-17 | [#12980](https://github.com/NVIDIA/TensorRT-LLM/pull/12980) | merged | [https://nvbugs/5626259][fix] Enable nemotron-h chunk prefill test | `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` |
| 2026-05-01 | [#13160](https://github.com/NVIDIA/TensorRT-LLM/pull/13160) | merged | [None][chore] improve gemm perf for nemotron in spark | `tensorrt_llm/_torch/models/modeling_nemotron_h.py` |
| 2026-05-13 | [#13837](https://github.com/NVIDIA/TensorRT-LLM/pull/13837) | merged | [None][test] Add func and perf case of nemotron-3-Nano-Omni model on DGX-Spark | `tests/integration/defs/examples/serve/test_configs/Nemotron3_Nano_Omni_30B_NVFP4.yml`, `tests/integration/defs/examples/serve/test_configs/Nemotron3_Super_120B_NVFP4.yml` |
| 2026-05-18 | [#13968](https://github.com/NVIDIA/TensorRT-LLM/pull/13968) | merged | [None][fix] Fix bugs related with nemotron-nas model | `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_nas_weight_mapper.py` |
| 2026-06-01 | [#14775](https://github.com/NVIDIA/TensorRT-LLM/pull/14775) | merged | [TRTLLM-12288][feat] Support Nemotron-H nvfp4 ckpt on Hopper | `tensorrt_llm/_torch/models/modeling_nemotron_h.py` |
| 2026-06-07 | [#14964](https://github.com/NVIDIA/TensorRT-LLM/pull/14964) | merged | [TRTLLM-13177][doc] Add Nemotron 3 Ultra doc | `examples/configs/curated/nemotron-3-ultra-throughput.yaml`, `examples/models/core/nemotron/README_nemotron_super_v3.md`, `docs/source/deployment-guide/deployment-guide-for-nemotron-3-on-trtllm.md` |
| 2026-06-24 | [#15294](https://github.com/NVIDIA/TensorRT-LLM/pull/15294) | merged | [https://nvbugs/6264844][fix] Fix wrong NCCL fallback in nemotron-h | `tensorrt_llm/_torch/models/modeling_nemotron_h.py` |
| 2026-07-01 | [#15573](https://github.com/NVIDIA/TensorRT-LLM/pull/15573) | merged | [None][feat] Support update weight for nemotron-h | `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_nemotron_h.py` |
| 2026-07-22 | [#15582](https://github.com/NVIDIA/TensorRT-LLM/pull/15582) | merged | [None][feat] Support Nemotron dynamic-tree MTP decoding | `tensorrt_llm/_torch/models/modeling_nemotron_h.py` |
| 2026-07-28 | [#16833](https://github.com/NVIDIA/TensorRT-LLM/pull/16833) | merged | [None][fix] Fix nemotron-h quant and loading config | `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` |
| 2026-08-15 | [#17609](https://github.com/NVIDIA/TensorRT-LLM/pull/17609) | merged | [None][test] Nemotron-Ultra-V3 perf-sanity cases (GB300); de-enroll DeepSeek-V3.2, Kimi-K2.5 & Llama cases | `tests/scripts/perf-sanity/aggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_nemotron-ultra-v3-fp4_50k2k_con1197_ctx16_dep4_gen1_dep8_eplb0_mtp3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_nemotron-ultra-v3-fp4_8k64k_con1_ctx1_dep4_gen1_tep4_eplb0_mtp5_ccb-NIXL.yaml` |
| 2026-08-17 | [#17601](https://github.com/NVIDIA/TensorRT-LLM/pull/17601) | merged | [TRTLLM-15100][test] Prune Nemotron-H functional and un… | `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` |
| 2026-09-02 | [#17858](https://github.com/NVIDIA/TensorRT-LLM/pull/17858) | merged | [TRTLLM-15040][test] Prune legacy Llama and Nemotron tests | `tests/unittest/_torch/modeling/test_modeling_nemotron_nas.py` |
| 2026-09-14 | [#18888](https://github.com/NVIDIA/TensorRT-LLM/pull/18888) | merged | [TRTLLM-15936][fix] Enable breakable prefill CUDA graphs (BCG) for Nemotron-H hybrid models | `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`, `tensorrt_llm/_torch/modules/mamba/mamba2_mixer.py`, `tensorrt_llm/_torch/compilation/utils.py` |
| 2026-09-15 | [#19168](https://github.com/NVIDIA/TensorRT-LLM/pull/19168) | merged | [https://nvbugs/6708111][fix] Load Nemotron-H saved by transformers>=5.13 | `tests/unittest/_torch/modeling/test_nemotron_h_layer_vocabulary.py`, `tensorrt_llm/tokenizer/tokenizer.py`, `tensorrt_llm/_torch/pyexecutor/config_utils.py` |
| 2026-09-17 | [#19146](https://github.com/NVIDIA/TensorRT-LLM/pull/19146) | merged | [None][chore] Name the Nemotron multimodal module for the family it serves instead of one of its three models | `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py`, `tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py`, `tests/unittest/_torch/modeling/test_nemotron_h_multimodal_preprocessing.py` |
| 2026-09-18 | [#19340](https://github.com/NVIDIA/TensorRT-LLM/pull/19340) | merged | [None][test] Add nemotron_3.5_lightning_30b_nvfp4 and nemotron_3.5_lightning_30b_bf16 func and perf cases on Spark | `tests/integration/defs/examples/serve/test_configs/Nemotron35_Lightning_30B.yml` |
| 2026-09-20 | [#19335](https://github.com/NVIDIA/TensorRT-LLM/pull/19335) | merged | [https://nvbugs/6777501][fix] Fix nemotron breakable cuda graph test parity check | `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` |
| 2026-09-22 | [#19151](https://github.com/NVIDIA/TensorRT-LLM/pull/19151) | merged | [TRTLLM-15820][feat] Expose Nemotron-H VL LoRA configuration hook | `tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py`, `tests/unittest/_torch/modules/tests_lora_modules/nemotron_h_lora_utils.py`, `tests/unittest/_torch/modules/tests_lora_modules/test_nemotron35_vl_lora_adapter.py` |
| 2026-09-26 | [#19558](https://github.com/NVIDIA/TensorRT-LLM/pull/19558) | merged | [None][fix] Fix quantized MTP head loading for Nemotron H | `tensorrt_llm/_torch/models/modeling_nemotron_h.py`, `tests/unittest/_torch/modeling/test_modeling_nemotron_h_moe_quant.py` |
| 2026-09-29 | [#19648](https://github.com/NVIDIA/TensorRT-LLM/pull/19648) | merged | [TRTLLM-15824][feat] Enable EVS for Nemotron Super 3.5 VL | `tests/unittest/_torch/modeling/test_nemotron_h_multimodal_preprocessing.py`, `tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py` |
| 2026-10-01 | [#19741](https://github.com/NVIDIA/TensorRT-LLM/pull/19741) | merged | [https://nvbugs/6625695][fix] Compare teacher-forced logits in the Nemotron VL video batch-equivalence test | `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py` |
| 2026-10-02 | [#19597](https://github.com/NVIDIA/TensorRT-LLM/pull/19597) | merged | [None][feat] Load quantized Nemotron-H MTP replacements | `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_nemotron_h.py`, `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py` |
| 2026-10-02 | [#19702](https://github.com/NVIDIA/TensorRT-LLM/pull/19702) | merged | [TRTLLM-15824][feat] Enable EVS handoff for Nemotron-H in EPD | `tests/unittest/_torch/modeling/test_nemotron_h_multimodal_preprocessing.py`, `tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py`, `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py` |
| 2026-10-14 | [#20046](https://github.com/NVIDIA/TensorRT-LLM/pull/20046) | merged | [None][test] Migrate Nemotron and Mamba validation to KV cache V2 | `tests/scripts/perf-sanity/disaggregated/h200_nemotron-super-fp8_8k1k_con64_ctx1_tp2_gen1_tp2_eplb0_mtp0_ccb-NIXL.yaml` |
| 2026-10-20 | [#20525](https://github.com/NVIDIA/TensorRT-LLM/pull/20525) | merged | [None][docs] Explain Nemotron's use of the Qwen3-Coder tool parser | `docs/source/deployment-guide/deployment-guide-for-nemotron-3-on-trtllm.md`, `tensorrt_llm/serve/tool_parser/qwen3_coder_parser.py` |
| 2026-10-23 | [#20422](https://github.com/NVIDIA/TensorRT-LLM/pull/20422) | merged | [https://nvbugs/6932723][feat] Support required tool choice for Nemotron Super 3.5 VL | `tests/unittest/llmapi/apps/data/nemotron_super_vl_chat_template.jinja`, `tensorrt_llm/serve/extensions/nemotron.py` |
| 2026-10-29 | [#20330](https://github.com/NVIDIA/TensorRT-LLM/pull/20330) | merged | [https://nvbugs/6758946][fix] Compare teacher-forced logits in the Nemotron VL image batch-equivalence test | `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py` |
| 2026-11-02 | [#20285](https://github.com/NVIDIA/TensorRT-LLM/pull/20285) | merged | [https://nvbugs/6787519][fix] Initialize Nemotron-H-Puzzle configuration correctly | `tensorrt_llm/_torch/models/modeling_nemotron_h.py`, `tests/unittest/_torch/modeling/test_nemotron_h_puzzle_config.py` |
| 2026-11-03 | [#21550](https://github.com/NVIDIA/TensorRT-LLM/pull/21550) | merged | [https://nvbugs/7013279][fix] Set host_cache_size 0 for the GB300 Nemotron-Ultra-V3 TEP4 MTP6 perf case | `tests/scripts/perf-sanity/aggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml` |
| 2026-11-25 | [#22864](https://github.com/NVIDIA/TensorRT-LLM/pull/22864) | merged | [None][fix] Map the Nemotron-H backbone embedding key to embed_tokens | `tests/unittest/_torch/models/checkpoints/hf/test_nemotron_h_weight_mapper.py`, `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` |
| 2026-12-04 | [#23302](https://github.com/NVIDIA/TensorRT-LLM/pull/23302) | merged | [None][test] Clean up QA multi-node perf configs: remove Kimi-K2.5 and unused configs, add Nemotron-Ultra-V3 | `tests/scripts/perf/disaggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml` |
| 2026-12-09 | [#23552](https://github.com/NVIDIA/TensorRT-LLM/pull/23552) | merged | [None][test] Prune Nemotron CI tests and tier the remaining coverage | `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`, `tests/scripts/perf/disaggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml`, `tests/scripts/perf-sanity/aggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml` |
| 2026-12-10 | [#22978](https://github.com/NVIDIA/TensorRT-LLM/pull/22978) | merged | [None][feat] Add Nemotron shortcut model support to Modeling V2 | `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/attention/qsa_paged_sparse_gqa_nvfp4.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/decoder.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/attention/qsa_paged_kv_store_nvfp4.py` |
| 2026-12-14 | [#23730](https://github.com/NVIDIA/TensorRT-LLM/pull/23730) | merged | [None][feat] Add online EPLB for Nemotron Shortcut | `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_online_eplb.py`, `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_routing.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/mxfp8__sm_10x__default/weights.py` |
| 2026-12-15 | [#23910](https://github.com/NVIDIA/TensorRT-LLM/pull/23910) | merged | [None][test] Add coverage for NemotronHForCausalLM | `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` |
| 2026-12-16 | [#23482](https://github.com/NVIDIA/TensorRT-LLM/pull/23482) | merged | [None][feat] Support 8-GPU BF16 Nemotron Shortcut TP8/DP8 on 2x4 SM100/SM103 and 1x8 SM103 | `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_decoder_math.py`, `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_routing.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/routing.py` |
| 2026-12-16 | [#23738](https://github.com/NVIDIA/TensorRT-LLM/pull/23738) | merged | [None][feat] Serve Nemotron Shortcut on Rubin (SM107) | `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_decoder_math.py`, `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_routing.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/decoder.py` |
| 2026-12-18 | [#24193](https://github.com/NVIDIA/TensorRT-LLM/pull/24193) | merged | [None][refactor] Migrate Nemotron Shortcut VLM to V2 composite | `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_multimodal_frontend.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/multimodal.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/vision.py` |
| 2026-12-18 | [#23857](https://github.com/NVIDIA/TensorRT-LLM/pull/23857) | merged | [None][perf] Fuse Nemotron Shortcut NVFP4 MoE with CuTe DSL | `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/ops/moe/test_nvfp4_fused_moe.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/moe/nvfp4_fused_moe.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/nvfp4__sm_10x__default/modeling.py` |
| 2026-12-21 | [#23484](https://github.com/NVIDIA/TensorRT-LLM/pull/23484) | merged | [None][feat] Add SM90 Hopper support for Nemotron Shortcut in Modeling V2 | `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_decoder_math.py`, `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_routing.py`, `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_sm90_quantized_weights.py` |
| 2026-12-21 | [#24010](https://github.com/NVIDIA/TensorRT-LLM/pull/24010) | merged | [None][perf] Add fused dense ops and low-M NVFP4/FP8 GEMM kernels for Nemotron Shortcut | `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/gemm/nvfp4_low_m.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/dense/wide_residual.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/gemm/fp8_merged.py` |
| 2026-12-21 | [#24011](https://github.com/NVIDIA/TensorRT-LLM/pull/24011) | merged | [None][perf] Add low-M NVFP4 MoE engine and fused router ops for Nemotron Shortcut | `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/moe/small_m_experts.py`, `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/ops/moe/test_modeling_v2_small_m_nvfp4_moe.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/moe/small_m_nvfp4_moe.py` |
| 2026-12-21 | [#24016](https://github.com/NVIDIA/TensorRT-LLM/pull/24016) | merged | [None][perf] Add fused MTP embed+eh_norm single-format OpWrappers for Nemotron Shortcut | `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/ops/norm/test_mtp_embed_eh_norm.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/dense/mtp_eh_norm.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/norm/mtp_embed_eh_norm_fp8.py` |
| 2026-12-21 | [#24013](https://github.com/NVIDIA/TensorRT-LLM/pull/24013) | merged | [None][perf] Add GDP replay, cuDNN chunked prefill, and coalesced causal conv1d for Nemotron Shortcut | `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/ops/ssm/test_gdp_prefill_ops.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/ssm/gdp_chunked.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/ssm/gdp_conv_prefill.py` |
| 2026-12-21 | [#24017](https://github.com/NVIDIA/TensorRT-LLM/pull/24017) | merged | [None][perf] Add opt-in BreakableCUDAGraph support for Nemotron Shortcut mixed/prefill steps | `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_breakable_prefill_graph.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/decoder.py`, `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_routing.py` |
| 2026-12-21 | [#24419](https://github.com/NVIDIA/TensorRT-LLM/pull/24419) | merged | [None][fix] Pass HAS_FP4_CVT=True to _e2m1x2 in Nemotron Shortcut MTP NVFP4 kernel | `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/dense/mtp_eh_norm.py` |

## Per-PR Diff Audit Cards

### PR #3447 - chore: Rename nvsmall to nemotron nas

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/3447
- Status/date: merged / 2025-04-10
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_nas.py`, `tests/unittest/_torch/modeling/test_modeling_nemotron_nas.py`; associated commits `a6a2ae6cc144`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +78/-75, 366 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_nas.py` renamed +11/-11 (22 lines); hunks: -21,7 +21,7; -69,7 +69,7 @@ def _create_linear_from_configs(model_config: ModelConfig[Pret...; symbols: NVSmallRotaryEmbedding, NemotronNASRotaryEmbedding, __init__, _create_linear_from_configs, touching `NVSmallRotaryEmbedding, NemotronNASRotaryEmbedding, __init__`; `tests/unittest/_torch/modeling/test_modeling_nemotron_nas.py` renamed +60/-58 (118 lines); hunks: -13,12 +13,13; -224,7 +225,8 @@ def __repr__(self) -> str:; symbols: __repr__, reduce_nvsmall_config, reduce_nemotron_nas_config, TestNVSmall, touching `__repr__, reduce_nvsmall_config, reduce_nemotron_nas_config`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_nas.py` renamed +11/-11 (22 lines); hunks: -21,7 +21,7; -69,7 +69,7 @@ def _create_linear_from_configs(model_config: ModelConfig[Pret...; symbols: NVSmallRotaryEmbedding, NemotronNASRotaryEmbedding, __init__, _create_linear_from_configs
  - `tests/unittest/_torch/modeling/test_modeling_nemotron_nas.py` renamed +60/-58 (118 lines); hunks: -13,12 +13,13; -224,7 +225,8 @@ def __repr__(self) -> str:; symbols: __repr__, reduce_nvsmall_config, reduce_nemotron_nas_config, TestNVSmall
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_nas.py
@@ -21,7 +21,7 @@
-class NVSmallRotaryEmbedding(RotaryEmbedding):
+class NemotronNASRotaryEmbedding(RotaryEmbedding):
@@ -69,7 +69,7 @@ def _create_linear_from_configs(model_config: ModelConfig[PretrainedConfig],
-class NVSmallAttention(Attention):
+class NemotronNASAttention(Attention):
@@ -88,7 +88,7 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig],
diff -- tests/unittest/_torch/modeling/test_modeling_nemotron_nas.py
@@ -13,12 +13,13 @@
-from tensorrt_llm._torch.models.modeling_nvsmall import NVSmallForCausalLM
+from tensorrt_llm._torch.models.modeling_nemotron_nas import \
+    NemotronNASForCausalLM
-NVSMALL_MINI_CONFIG = {
+NEMOTRON_NAS_MINI_CONFIG = {
@@ -224,7 +225,8 @@ def __repr__(self) -> str:
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_nas.py` renamed +11/-11
  - tests: `tests/unittest/_torch/modeling/test_modeling_nemotron_nas.py` renamed +60/-58
- Risk and verification: The diff ships test coverage in `tests/integration/defs/.test_durations`, `tests/integration/test_lists/test-db/l0_a30.yml`, `tests/integration/test_lists/test-db/l0_l40s.yml`, `tests/unittest/_torch/auto_deploy/integration/test_ad_build.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3430 - feat: Nemotron-H model support

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/3430
- Status/date: merged / 2025-04-16
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_h.py`, `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`; associated commits `0bda1f9780d8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +3211/-427, 3783 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_h.py` added +331/-0 (331 lines); hunks: -0,0 +1,331; symbols: split, relu2, NemotronHConfig, MLPLayer, touching `split, relu2, NemotronHConfig`; `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` renamed +48/-37 (85 lines); hunks: -7,14 +7,19; -30,52 +35,46; symbols: TestMambaHybrid, TestNemotronH, test_mamba_hybrid_sanity, test_nemotron_h_sanity, touching `TestMambaHybrid, TestNemotronH, test_mamba_hybrid_sanity`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_h.py` added +331/-0 (331 lines); hunks: -0,0 +1,331; symbols: split, relu2, NemotronHConfig, MLPLayer
  - `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` renamed +48/-37 (85 lines); hunks: -7,14 +7,19; -30,52 +35,46; symbols: TestMambaHybrid, TestNemotronH, test_mamba_hybrid_sanity, test_nemotron_h_sanity
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h.py
@@ -0,0 +1,331 @@
+from typing import Dict, Optional
+import torch
+from torch import nn
+from torch.nn import functional as F
+try:
+    from transformer_engine.pytorch import RMSNorm
diff -- tests/unittest/_torch/modeling/test_modeling_nemotron_h.py
@@ -7,14 +7,19 @@
-from tensorrt_llm._torch.models.modeling_mamba_hybrid import (
-    MambaHybridConfig, MambaHybridForCausalLM)
-from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
+# isort: off
+from tensorrt_llm._torch.models.modeling_nemotron_h import (NemotronHConfig,
+                                                            NemotronHForCausalLM
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_h.py` added +331/-0
  - tests: `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` renamed +48/-37
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3646 - Fix rotary_emb param in NemotronH attention

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/3646
- Status/date: merged / 2025-04-17
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; associated commits `a06bff505201`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +0/-1, 8 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +0/-1 (1 lines); hunks: -77,7 +77,6 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +0/-1 (1 lines); hunks: -77,7 +77,6 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h.py
@@ -77,7 +77,6 @@ def __init__(
-            rotary_emb=None,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3632 - Update Nemotron Super and Ultra in Supported Models and add an example

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/3632
- Status/date: merged / 2025-04-20
- Trace source: `git log --name-only -- <model-files>` found it through `examples/models/core/nemotron_nas/README.md`; associated commits `f7c2eb4fa2dc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +9/-2, 39 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `examples/models/core/nemotron_nas/README.md` modified +3/-0 (3 lines); hunks: -16,6 +16,9 @@ The TensorRT-LLM Nemotron-NAS implementation can be found in [...; `examples/pytorch/README.md` modified +6/-2 (8 lines); hunks: -23,6 +23,9 @@ python3 quickstart_advanced.py --model_dir nvidia/Llama-3.1-8B...; -42,7 +45,6 @@ python3 quickstart_multimodal.py --model_dir Efficient-Large-M....
- Code diff details:
  - `examples/models/core/nemotron_nas/README.md` modified +3/-0 (3 lines); hunks: -16,6 +16,9 @@ The TensorRT-LLM Nemotron-NAS implementation can be found in [...
  - `examples/pytorch/README.md` modified +6/-2 (8 lines); hunks: -23,6 +23,9 @@ python3 quickstart_advanced.py --model_dir nvidia/Llama-3.1-8B...; -42,7 +45,6 @@ python3 quickstart_multimodal.py --model_dir Efficient-Large-M...
- Key code excerpts:

```diff
diff -- examples/models/core/nemotron_nas/README.md
@@ -16,6 +16,9 @@ The TensorRT-LLM Nemotron-NAS implementation can be found in [tensorrt_llm/model
+The recommended flow for using Nemotron-NAS models is through TRTLLM's PyTorch-based flow.
+An example of how to run `Nemotron-NAS` models through the PyTorch workflow can be found in the [PyTorch quickstart example](../../../pytorch/README.md).
diff -- examples/pytorch/README.md
@@ -23,6 +23,9 @@ python3 quickstart_advanced.py --model_dir nvidia/Llama-3.1-8B-Instruct-FP8 --tp
+# BF16 + TP=8
+python3 quickstart_advanced.py --model_dir nvidia/Llama-3_1-Nemotron-Ultra-253B-v1 --tp_size 8
@@ -42,7 +45,6 @@ python3 quickstart_multimodal.py --model_dir Efficient-Large-Model/NVILA-8B --mo
-| `DeciLMForCausalLM` | Nemotron | `nvidia/Llama-3_1-Nemotron-51B-Instruct` | L |
@@ -52,7 +54,9 @@ python3 quickstart_multimodal.py --model_dir Efficient-Large-Model/NVILA-8B --mo
-| `NemotronNASForCausalLM` | NemotronNAS | `nvidia/Llama-3_3-Nemotron-Super-49B-v1` | L |
```

- Extracted files (not manually reviewed):
  - docs: `examples/models/core/nemotron_nas/README.md` modified +3/-0; `examples/pytorch/README.md` modified +6/-2
- Risk and verification: This is mostly docs/examples in `examples/models/core/nemotron_nas/README.md`, `examples/pytorch/README.md`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #4180 - add changes for fp8, nemotron-nas, API

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/4180
- Status/date: merged / 2025-05-18
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_nas.py`; associated commits `27afcb9928f2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +370/-85, 745 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_nas.py` modified +41/-5 (46 lines); hunks: -1,10 +1,12; -75,8 +77,12 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig],; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_nas.py` modified +41/-5 (46 lines); hunks: -1,10 +1,12; -75,8 +77,12 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig],; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_nas.py
@@ -1,10 +1,12 @@
-from typing import Any, Dict
+from typing import Any, Dict, Optional
+from tensorrt_llm.lora_manager import HfLoraLoader
+from tensorrt_llm.models.convert_utils import split_matrix_tp
@@ -75,8 +77,12 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig],
+        lora_params: Optional[dict] = None,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_nas.py` modified +41/-5
- Risk and verification: The diff ships test coverage in `tests/integration/test_lists/test-db/l0_dgx_h200.yml`, `tests/unittest/api_stability/references/llm.yaml`, `tests/unittest/api_stability/references_committed/llm.yaml`, `tests/unittest/llmapi/test_llm_pytorch.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4444 - [TRTLLM-5085][fix] Nemotron H correctness test

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/4444
- Status/date: merged / 2025-05-20
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`; associated commits `7b09cd904d34`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +340/-109, 496 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +340/-109 (449 lines); hunks: -1,5 +1,4; -13,80 +12,190; symbols: get_logprobs, _generate, generate, TestNemotronH, touching `get_logprobs, _generate, generate`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +340/-109 (449 lines); hunks: -1,5 +1,4; -13,80 +12,190; symbols: get_logprobs, _generate, generate, TestNemotronH
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_nemotron_h.py
@@ -1,5 +1,4 @@
-from copy import deepcopy
@@ -13,80 +12,190 @@
+from transformers import AutoTokenizer, PreTrainedTokenizerBase
+from utils.llm_data import llm_models_root
+from utils.util import skip_gpu_memory_less_than
+from tensorrt_llm._torch.pyexecutor.model_engine import load_weights
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +340/-109
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4494 - [TRTLLM-4783][feat] Mamba2 kernel updates for Nemotron-H

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/4494
- Status/date: merged / 2025-06-01
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; associated commits `bf9cd11fd498`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 23 files, +2562/-412, 3575 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +28/-21 (49 lines); hunks: -1,22 +1,33; -112,26 +123,24 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +28/-21 (49 lines); hunks: -1,22 +1,33; -112,26 +123,24 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h.py
@@ -1,22 +1,33 @@
+# SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +28/-21
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/thop/test_causal_conv1d_op.py`, `tests/unittest/_torch/thop/test_mamba2_chunk_ss_update.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4954 - [nvbug 5325284][fix] Increase Nemotron-H warmup request robustness

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/4954
- Status/date: merged / 2025-06-10
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`; associated commits `f121f13ddfa7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +286/-256, 610 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +265/-233 (498 lines); hunks: -1,5 +1,3; -16,11 +14,14; symbols: get_logprobs, generate, TestNemotronH, test_nemotron_h_correctness, touching `get_logprobs, generate, TestNemotronH`; `tensorrt_llm/_torch/modules/mamba/mamba2_mixer.py` modified +18/-22 (40 lines); hunks: -154,11 +154,6 @@ def forward(; -167,11 +162,18 @@ def forward(; symbols: forward, touching `forward`; `tensorrt_llm/_torch/pyexecutor/resource_manager.py` modified +3/-1 (4 lines); hunks: -578,7 +578,9 @@ def __init__(; symbols: __init__, prepare_mamba_cache_blocks, touching `__init__, prepare_mamba_cache_blocks`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +265/-233 (498 lines); hunks: -1,5 +1,3; -16,11 +14,14; symbols: get_logprobs, generate, TestNemotronH, test_nemotron_h_correctness
  - `tensorrt_llm/_torch/modules/mamba/mamba2_mixer.py` modified +18/-22 (40 lines); hunks: -154,11 +154,6 @@ def forward(; -167,11 +162,18 @@ def forward(; symbols: forward
  - `tensorrt_llm/_torch/pyexecutor/resource_manager.py` modified +3/-1 (4 lines); hunks: -578,7 +578,9 @@ def __init__(; symbols: __init__, prepare_mamba_cache_blocks
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_nemotron_h.py
@@ -1,5 +1,3 @@
-import unittest
@@ -16,11 +14,14 @@
+from tensorrt_llm._torch import LLM
-from tensorrt_llm.bindings.executor import KvCacheConfig
+from tensorrt_llm.bindings.executor import KvCacheConfig as KvCacheConfigCpp
+from tensorrt_llm.llmapi import KvCacheConfig
diff -- tensorrt_llm/_torch/modules/mamba/mamba2_mixer.py
@@ -154,11 +154,6 @@ def forward(
-        # warm up does not prepare resources, there are two warmup requests
-        is_warmup = attn_metadata.kv_cache_manager is None or attn_metadata.request_ids == [
-            0
-        ]
@@ -167,11 +162,18 @@ def forward(
-        # handle warm up request
diff -- tensorrt_llm/_torch/pyexecutor/resource_manager.py
@@ -578,7 +578,9 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +265/-233
  - runtime: `tensorrt_llm/_torch/modules/mamba/mamba2_mixer.py` modified +18/-22; `tensorrt_llm/_torch/pyexecutor/resource_manager.py` modified +3/-1
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #5097 - [test] Use LLM API for Nemotron-H correctness test

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/5097
- Status/date: merged / 2025-06-12
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`; associated commits `06d9f1e2f6c4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +135/-356, 552 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +135/-356 (491 lines); hunks: -1,26 +1,10; -31,236 +15,43 @@ def get_logprobs(token_ids: torch.Tensor, logits: torch.Ten...; symbols: get_logprobs, _generate, extract_prefill_logprobs, generate, touching `get_logprobs, _generate, extract_prefill_logprobs`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +135/-356 (491 lines); hunks: -1,26 +1,10; -31,236 +15,43 @@ def get_logprobs(token_ids: torch.Tensor, logits: torch.Ten...; symbols: get_logprobs, _generate, extract_prefill_logprobs, generate
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_nemotron_h.py
@@ -1,26 +1,10 @@
-import tensorrt_llm
-from tensorrt_llm._torch.attention_backend.utils import get_attention_backend
-from tensorrt_llm._torch.metadata import KVCacheParams
-from tensorrt_llm._torch.model_config import ModelConfig
-# isort: off
-from tensorrt_llm._torch.models.modeling_nemotron_h import (NemotronHConfig,
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +135/-356
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #5202 - [fix][test] Speedup Nemotron NAS unittests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/5202
- Status/date: merged / 2025-06-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_nemotron_nas.py`; associated commits `4eade3ae3349`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +11/-8, 40 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_nemotron_nas.py` modified +11/-8 (19 lines); hunks: -5,7 +5,8; -371,20 +372,22 @@ def test_nemotron_nas_allclose_to_hf(self, scenario: Scena...; symbols: test_nemotron_nas_allclose_to_hf, DeciLMForCausalLM, touching `test_nemotron_nas_allclose_to_hf, DeciLMForCausalLM`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_nemotron_nas.py` modified +11/-8 (19 lines); hunks: -5,7 +5,8; -371,20 +372,22 @@ def test_nemotron_nas_allclose_to_hf(self, scenario: Scena...; symbols: test_nemotron_nas_allclose_to_hf, DeciLMForCausalLM
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_nemotron_nas.py
@@ -5,7 +5,8 @@
-from transformers import AutoConfig, AutoModelForCausalLM
+from transformers import AutoConfig
+from transformers.dynamic_module_utils import get_class_from_dynamic_module
@@ -371,20 +372,22 @@ def test_nemotron_nas_allclose_to_hf(self, scenario: Scenario) -> None:
+        nemotron_nas_ckpt = llm_models_root(
+        ) / "nemotron-nas/Llama-3_1-Nemotron-51B-Instruct"
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_nemotron_nas.py` modified +11/-8
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/modeling/test_modeling_nemotron_nas.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4906 - feat: Add support for YARN in NemotronNAS models

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/4906
- Status/date: merged / 2025-06-29
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_nas.py`; associated commits `de9779900c4c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +14/-6, 59 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_nas.py` modified +12/-3 (15 lines); hunks: -4,7 +4,7; -48,19 +48,28 @@ def _create_linear_from_configs(model_config: ModelConfig[Pr...; symbols: _create_linear_from_configs, NemotronNASAttention, __init__, touching `_create_linear_from_configs, NemotronNASAttention, __init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_nas.py` modified +12/-3 (15 lines); hunks: -4,7 +4,7; -48,19 +48,28 @@ def _create_linear_from_configs(model_config: ModelConfig[Pr...; symbols: _create_linear_from_configs, NemotronNASAttention, __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_nas.py
@@ -4,7 +4,7 @@
-from tensorrt_llm.functional import PositionEmbeddingType
+from tensorrt_llm.functional import PositionEmbeddingType, RotaryScalingType
@@ -48,19 +48,28 @@ def _create_linear_from_configs(model_config: ModelConfig[PretrainedConfig],
+    NON_NEOX_TYPES = ("mistral_yarn", "rope_llama4")
+        is_neox = getattr(model_config.pretrained_config,
+                          "position_embedding_type",
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_nas.py` modified +12/-3
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/attention_backend/interface.py`, `tensorrt_llm/_torch/attention_backend/trtllm.py`, `tensorrt_llm/_torch/models/modeling_nemotron_nas.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #5646 - [TRTLLM-4923][feat] Enable CUDA graphs for Nemotron-H

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/5646
- Status/date: merged / 2025-07-03
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`; associated commits `7dbecf7272ba`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +89/-20, 160 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +84/-7 (91 lines); hunks: -5,6 +5,7; -28,25 +29,36 @@ def extract_decode_logprobs(result: RequestOutput,; symbols: extract_decode_logprobs, create_nemotron_h_llm, test_nemotron_h_correctness, test_nemotron_h_cuda_graph_overlap_scheduler, touching `extract_decode_logprobs, create_nemotron_h_llm, test_nemotron_h_correctness`; `tensorrt_llm/_torch/modules/mamba/mamba2_mixer.py` modified +2/-9 (11 lines); hunks: -163,15 +163,8 @@ def forward(; symbols: forward, touching `forward`; `tensorrt_llm/_torch/pyexecutor/resource_manager.py` modified +3/-4 (7 lines); hunks: -593,7 +593,7 @@ def __init__(; -610,9 +610,8 @@ def prepare_mamba_cache_blocks(self, request_ids: List[int]):; symbols: __init__, prepare_mamba_cache_blocks, free_mamba_cache_blocks, touching `__init__, prepare_mamba_cache_blocks, free_mamba_cache_blocks`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +84/-7 (91 lines); hunks: -5,6 +5,7; -28,25 +29,36 @@ def extract_decode_logprobs(result: RequestOutput,; symbols: extract_decode_logprobs, create_nemotron_h_llm, test_nemotron_h_correctness, test_nemotron_h_cuda_graph_overlap_scheduler
  - `tensorrt_llm/_torch/modules/mamba/mamba2_mixer.py` modified +2/-9 (11 lines); hunks: -163,15 +163,8 @@ def forward(; symbols: forward
  - `tensorrt_llm/_torch/pyexecutor/resource_manager.py` modified +3/-4 (7 lines); hunks: -593,7 +593,7 @@ def __init__(; -610,9 +610,8 @@ def prepare_mamba_cache_blocks(self, request_ids: List[int]):; symbols: __init__, prepare_mamba_cache_blocks, free_mamba_cache_blocks
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_nemotron_h.py
@@ -5,6 +5,7 @@
+from tensorrt_llm.llmapi.llm_args import CudaGraphConfig
@@ -28,25 +29,36 @@ def extract_decode_logprobs(result: RequestOutput,
+def create_nemotron_h_llm(use_cuda_graph, disable_overlap_scheduler,
+                          max_batch_size):
+    """Create LLM with specific overlap scheduler setting"""
+    model_dir = f"{llm_models_root(check=True)}/Nemotron-H-8B-Base-8K"
diff -- tensorrt_llm/_torch/modules/mamba/mamba2_mixer.py
@@ -163,15 +163,8 @@ def forward(
-        state_indices = attn_metadata.kv_cache_manager.get_state_indices()
-        # warm up does not prepare resources, so no relevant state indices
-        is_warmup = state_indices.numel() == 0
-        if is_warmup:
-            # in this case, assume batch takes first indices in mamba cache
-            state_indices = torch.arange(num_prefills + num_decodes,
diff -- tensorrt_llm/_torch/pyexecutor/resource_manager.py
@@ -593,7 +593,7 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +84/-7
  - runtime: `tensorrt_llm/_torch/modules/mamba/mamba2_mixer.py` modified +2/-9; `tensorrt_llm/_torch/pyexecutor/resource_manager.py` modified +3/-4
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #6455 - [Perf]: Add residual, norm for nemotron_nas models

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/6455
- Status/date: merged / 2025-07-30
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_nas.py`; associated commits `e67f4da9b5c0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +47/-7, 84 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_nas.py` modified +47/-7 (54 lines); hunks: -149,29 +149,36 @@ def forward(; -225,6 +232,39 @@ def __init__(self, model_config):; symbols: forward, NemotronNASModel, __init__, NemotronNASForCausalLM, touching `forward, NemotronNASModel, __init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_nas.py` modified +47/-7 (54 lines); hunks: -149,29 +149,36 @@ def forward(; -225,6 +232,39 @@ def __init__(self, model_config):; symbols: forward, NemotronNASModel, __init__, NemotronNASForCausalLM
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_nas.py
@@ -149,29 +149,36 @@ def forward(
+        residual: Optional[torch.Tensor] = None,
-            residual = hidden_states
-            hidden_states = self.input_layernorm(hidden_states)
+            if residual is None:
+                residual = hidden_states
+                hidden_states = self.input_layernorm(hidden_states)
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_nas.py` modified +47/-7
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_nemotron_nas.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #6485 - [https://nvbugs/5404046][fix] Fix Nemotron-H flaky CUDA graph / overlap scheduler test

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/6485
- Status/date: merged / 2025-07-31
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`; associated commits `6d5da9f7c299`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +35/-22, 89 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +35/-22 (57 lines); hunks: -1,4 +1,3; -238,15 +237,15 @@ def test_nemotron_h_correctness():; symbols: test_nemotron_h_correctness, test_nemotron_h_cuda_graph_overlap_scheduler, touching `test_nemotron_h_correctness, test_nemotron_h_cuda_graph_overlap_scheduler`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +35/-22 (57 lines); hunks: -1,4 +1,3; -238,15 +237,15 @@ def test_nemotron_h_correctness():; symbols: test_nemotron_h_correctness, test_nemotron_h_cuda_graph_overlap_scheduler
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_nemotron_h.py
@@ -1,4 +1,3 @@
-import pytest
@@ -238,15 +237,15 @@ def test_nemotron_h_correctness():
-@pytest.mark.skip(reason="https://nvbugs/5404046")
-        "Tell me something I don't know about the future of AI",
-        "The president of the United States is",
-        "The capital of France is",
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +35/-22
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #6866 - [None][feat] Support running heterogeneous model execution for Nemotron-H

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/6866
- Status/date: merged / 2025-08-13
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; associated commits `bda42f8c3a3e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +9/-1, 18 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +9/-1 (10 lines); hunks: -63,8 +63,16 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +9/-1 (10 lines); hunks: -63,8 +63,16 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h.py
@@ -63,8 +63,16 @@ def __init__(
+        if isinstance(config.intermediate_size, list):
+            if len(config.intermediate_size) == 1:
+                intermediate_size = config.intermediate_size[0]
+            else:
+                intermediate_size = config.intermediate_size[layer_idx]
+        else:
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +9/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #6996 - [https://nvbugs/5458874][fix] Fix Nemotron-H flaky CUDA graph / overlap scheduler test

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/6996
- Status/date: merged / 2025-08-19
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`; associated commits `f0bfb49219a8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +14/-4, 35 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +14/-4 (18 lines); hunks: -247,7 +247,6 @@ def test_nemotron_h_correctness(mamba_ssm_cache_dtype):; -317,12 +316,23 @@ def test_nemotron_h_cuda_graph_overlap_scheduler():; symbols: test_nemotron_h_correctness, test_nemotron_h_cuda_graph_overlap_scheduler, touching `test_nemotron_h_correctness, test_nemotron_h_cuda_graph_overlap_scheduler`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +14/-4 (18 lines); hunks: -247,7 +247,6 @@ def test_nemotron_h_correctness(mamba_ssm_cache_dtype):; -317,12 +316,23 @@ def test_nemotron_h_cuda_graph_overlap_scheduler():; symbols: test_nemotron_h_correctness, test_nemotron_h_cuda_graph_overlap_scheduler
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_nemotron_h.py
@@ -247,7 +247,6 @@ def test_nemotron_h_correctness(mamba_ssm_cache_dtype):
-@pytest.mark.skip(reason="https://nvbugs/5458874")
@@ -317,12 +316,23 @@ def test_nemotron_h_cuda_graph_overlap_scheduler():
+        # Similar comparison for with / without overlap scheduler, compare logits of first generation step (2nd generated token)
-            with_cg_no_overlap.outputs[0].generation_logits,
-            with_cg_with_overlap.outputs[0].generation_logits,
+            with_cg_no_overlap.outputs[0].generation_logits[1, :],
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +14/-4
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #6334 - [TRTLLM-4921][feat] Enable chunked prefill for Nemotron-H

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/6334
- Status/date: merged / 2025-08-22
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_h.py`, `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`; associated commits `c232ba8157eb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +540/-55, 959 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +3/-1 (4 lines); hunks: -221,7 +221,9 @@ def forward(; symbols: forward, touching `forward`; `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +64/-1 (65 lines); hunks: -33,7 +33,9 @@ def extract_decode_logprobs(result: RequestOutput,; -47,6 +49,8 @@ def create_nemotron_h_llm(use_cuda_graph,; symbols: extract_decode_logprobs, create_nemotron_h_llm, test_nemotron_h_cuda_graph_overlap_scheduler, test_nemotron_h_chunked_prefill, touching `extract_decode_logprobs, create_nemotron_h_llm, test_nemotron_h_cuda_graph_overlap_scheduler`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +3/-1 (4 lines); hunks: -221,7 +221,9 @@ def forward(; symbols: forward
  - `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +64/-1 (65 lines); hunks: -33,7 +33,9 @@ def extract_decode_logprobs(result: RequestOutput,; -47,6 +49,8 @@ def create_nemotron_h_llm(use_cuda_graph,; symbols: extract_decode_logprobs, create_nemotron_h_llm, test_nemotron_h_cuda_graph_overlap_scheduler, test_nemotron_h_chunked_prefill
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h.py
@@ -221,7 +221,9 @@ def forward(
-            self.mamba_metadata = Mamba2Metadata(attn_metadata.max_num_requests)
+            self.mamba_metadata = Mamba2Metadata(
+                attn_metadata.max_num_requests,
+                chunk_size=self.model_config.pretrained_config.chunk_size)
diff -- tests/unittest/_torch/modeling/test_modeling_nemotron_h.py
@@ -33,7 +33,9 @@ def extract_decode_logprobs(result: RequestOutput,
-                          mamba_ssm_cache_dtype=None):
+                          mamba_ssm_cache_dtype=None,
+                          enable_chunked_prefill=False,
+                          max_num_tokens=None):
@@ -47,6 +49,8 @@ def create_nemotron_h_llm(use_cuda_graph,
+        enable_chunked_prefill=enable_chunked_prefill,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +3/-1
  - tests: `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +64/-1
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`, `tests/unittest/_torch/thop/test_causal_conv1d_op.py`, `tests/unittest/_torch/thop/test_mamba2_chunk_ss_update.py`, `tests/unittest/utils/torch_ref.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #7589 - [None][fix] enable NvFP4/FP8 quantization for Nemotron-H architecture

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/7589
- Status/date: merged / 2025-09-09
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; associated commits `6e712dd1cc2e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +44/-20, 106 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +2/-1 (3 lines); hunks: -13,6 +13,7; -255,7 +256,7 @@ def __init__(; symbols: __init__, touching `__init__`; `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +1/-1 (2 lines); hunks: -34,7 +34,7 @@ def preprocess_weights(self, weights: dict) -> dict:; symbols: preprocess_weights, touching `preprocess_weights`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +2/-1 (3 lines); hunks: -13,6 +13,7; -255,7 +256,7 @@ def __init__(; symbols: __init__
  - `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +1/-1 (2 lines); hunks: -34,7 +34,7 @@ def preprocess_weights(self, weights: dict) -> dict:; symbols: preprocess_weights
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h.py
@@ -13,6 +13,7 @@
+import re
@@ -255,7 +256,7 @@ def __init__(
-                k.replace('model.layers.backbone', 'model')
+                re.sub(r'(model\.layers\.)?backbone', 'model', k)
diff -- tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py
@@ -34,7 +34,7 @@ def preprocess_weights(self, weights: dict) -> dict:
-            if "_scale" in key and weights[name].dim() == 0:
+            if "_scale" in key:
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +2/-1; `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_nemotron_h.py`, `tensorrt_llm/_torch/models/modeling_utils.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #8697 - [None][fix] Properly raise error for nemotron H models

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/8697
- Status/date: merged / 2025-10-28
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; associated commits `cdc9e5e64566`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-1, 9 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +1/-1 (2 lines); hunks: -161,7 +161,7 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +1/-1 (2 lines); hunks: -161,7 +161,7 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h.py
@@ -161,7 +161,7 @@ def __init__(
-            ValueError(f"{layer_type} is not supported")
+            raise ValueError(f"{layer_type} is not supported")
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #8985 - [None][feat] add specdec to nemotron nas

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/8985
- Status/date: merged / 2025-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_nas.py`; associated commits `a7c0b54ce7d4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +15/-8, 71 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_nas.py` modified +15/-8 (23 lines); hunks: -17,8 +17,9; -117,6 +118,7 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig],; symbols: _ffn_mult_to_intermediate_size, __init__, forward, touching `_ffn_mult_to_intermediate_size, __init__, forward`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_nas.py` modified +15/-8 (23 lines); hunks: -17,8 +17,9; -117,6 +118,7 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig],; symbols: _ffn_mult_to_intermediate_size, __init__, forward
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_nas.py
@@ -17,8 +17,9 @@
-from .modeling_utils import (DecoderModel, DecoderModelForCausalLM,
-                             register_auto_model)
+from ..speculative import SpecMetadata
+from .modeling_speculative import SpecDecOneEngineForCausalLM
+from .modeling_utils import DecoderModel, register_auto_model
@@ -117,6 +118,7 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig],
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_nas.py` modified +15/-8
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_nemotron_nas.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #9993 - [https://nvbugs/5721644][fix] Update tests for nemotron_h

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/9993
- Status/date: merged / 2025-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`; associated commits `601c29ca7349`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +123/-64, 276 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +69/-60 (129 lines); hunks: -1,12 +1,12; -37,9 +37,15 @@ def create_nemotron_h_llm(model_folder,; symbols: create_nemotron_h_llm, test_nemotron_h_sanity, test_nemotron_h_correctness, touching `create_nemotron_h_llm, test_nemotron_h_sanity, test_nemotron_h_correctness`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +69/-60 (129 lines); hunks: -1,12 +1,12; -37,9 +37,15 @@ def create_nemotron_h_llm(model_folder,; symbols: create_nemotron_h_llm, test_nemotron_h_sanity, test_nemotron_h_correctness
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_nemotron_h.py
@@ -1,12 +1,12 @@
-from utils.util import similar, skip_gpu_memory_less_than
+from utils.util import skip_fp8_pre_ada, skip_gpu_memory_less_than
-from tensorrt_llm.llmapi.llm_args import CudaGraphConfig
+from tensorrt_llm.llmapi.llm_args import CudaGraphConfig, LoadFormat
@@ -37,9 +37,15 @@ def create_nemotron_h_llm(model_folder,
-                          max_num_tokens=8192):
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +69/-60
- Risk and verification: The diff ships test coverage in `tests/integration/defs/accuracy/references/gsm8k.yaml`, `tests/integration/defs/accuracy/references/mmlu.yaml`, `tests/integration/defs/accuracy/test_llm_api_pytorch.py`, `tests/integration/test_lists/qa/llm_function_core.txt`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #10118 - [None][feat] Support multi-gpu running for nemotron-v3-nano and super

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/10118
- Status/date: merged / 2025-12-26
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; associated commits `14554ab3f33c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +122/-40, 319 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +41/-32 (73 lines); hunks: -15,6 +15,30 @@ def preprocess_weights(self, weights: dict) -> dict:; -36,7 +60,12 @@ def preprocess_weights(self, weights: dict) -> dict:; symbols: preprocess_weights, _split_mamba2_mixer_in_proj, touching `preprocess_weights, _split_mamba2_mixer_in_proj`; `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +15/-2 (17 lines); hunks: -26,6 +26,7; -124,7 +125,7 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +41/-32 (73 lines); hunks: -15,6 +15,30 @@ def preprocess_weights(self, weights: dict) -> dict:; -36,7 +60,12 @@ def preprocess_weights(self, weights: dict) -> dict:; symbols: preprocess_weights, _split_mamba2_mixer_in_proj
  - `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +15/-2 (17 lines); hunks: -26,6 +26,7; -124,7 +125,7 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py
@@ -15,6 +15,30 @@ def preprocess_weights(self, weights: dict) -> dict:
+        def _split_mamba2_mixer_in_proj(w: torch.Tensor) -> torch.Tensor:
+            # Special handling for Mamba2 mixer in_proj.weights and scales.
+            in_proj_z, in_proj_x, in_proj_b, in_proj_c, in_proj_dt = torch.split(
+                w, [
+                    d_inner, d_inner, n_groups * d_state, n_groups * d_state,
+                    nheads
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h.py
@@ -26,6 +26,7 @@
+from ..distributed import AllReduce
@@ -124,7 +125,7 @@ def __init__(
-        self.reduce_results = True
+        self.reduce_results = False
@@ -144,6 +145,7 @@ def __init__(
+        self.mapping = model_config.mapping
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +41/-32; `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +15/-2
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py`, `tensorrt_llm/_torch/models/checkpoints/hf/weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #10347 - [TRTLLM-10060][feat] Enable attention dp for Nemotron Super v3.

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/10347
- Status/date: merged / 2026-01-13
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; associated commits `bdaee87895d1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +75/-30, 254 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +38/-14 (52 lines); hunks: -32,7 +32,7; -85,8 +85,10 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`; `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +1/-1 (2 lines); hunks: -11,7 +11,7 @@ class NemotronHHfWeightMapper(HfWeightMapper):; symbols: NemotronHHfWeightMapper, preprocess_weights, touching `NemotronHHfWeightMapper, preprocess_weights`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +38/-14 (52 lines); hunks: -32,7 +32,7; -85,8 +85,10 @@ def __init__(; symbols: __init__, forward
  - `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +1/-1 (2 lines); hunks: -11,7 +11,7 @@ class NemotronHHfWeightMapper(HfWeightMapper):; symbols: NemotronHHfWeightMapper, preprocess_weights
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h.py
@@ -32,7 +32,7 @@
-from ..modules.linear import Linear
+from ..modules.linear import Linear, TensorParallelMode
@@ -85,8 +85,10 @@ def __init__(
+        reduce_output: bool = False,
@@ -97,6 +99,7 @@ def __init__(
+            reduce_output=reduce_output,
diff -- tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py
@@ -11,7 +11,7 @@ class NemotronHHfWeightMapper(HfWeightMapper):
-        tp_size = self.config.mapping.tp_size
+        tp_size = 1 if self.config.mapping.enable_attention_dp else self.config.mapping.tp_size
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +38/-14; `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +1/-1
- Risk and verification: The diff ships test coverage in `tests/integration/defs/accuracy/test_llm_api_pytorch.py`, `tests/integration/test_lists/qa/llm_function_core.txt`, `tests/integration/test_lists/test-db/l0_dgx_b200.yml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #10754 - [TRTLLM-10062][feat] Enable MTP for Nemotron Super

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/10754
- Status/date: merged / 2026-01-26
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; associated commits `ff0dd6076e9e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +2244/-313, 3309 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +294/-14 (308 lines); hunks: -14,7 +14,7; -37,9 +37,11; symbols: NemotronHConfig, forward, __init__, touching `NemotronHConfig, forward, __init__`; `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +11/-0 (11 lines); hunks: -1,5 +1,6; -55,6 +56,16 @@ def _split_mamba2_mixer_in_proj(w: torch.Tensor) -> torch.Ten...; symbols: _split_mamba2_mixer_in_proj, touching `_split_mamba2_mixer_in_proj`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +294/-14 (308 lines); hunks: -14,7 +14,7; -37,9 +37,11; symbols: NemotronHConfig, forward, __init__
  - `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +11/-0 (11 lines); hunks: -1,5 +1,6; -55,6 +56,16 @@ def _split_mamba2_mixer_in_proj(w: torch.Tensor) -> torch.Ten...; symbols: _split_mamba2_mixer_in_proj
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h.py
@@ -14,7 +14,7 @@
-from typing import Dict, Optional
+from typing import Dict, List, Optional
@@ -37,9 +37,11 @@
+from ..speculative import SpecMetadata
-from .modeling_utils import (DecoderModel, DecoderModelForCausalLM,
-                             register_auto_model)
diff -- tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py
@@ -1,5 +1,6 @@
+import tensorrt_llm.logger as logger
@@ -55,6 +56,16 @@ def _split_mamba2_mixer_in_proj(w: torch.Tensor) -> torch.Tensor:
+            # MTP layers are stored as mtp.layers.0.xxx (sublayer 0, Attention) and mtp.layers.1.xxx (sublayer 1, MoE)
+            if "mtp.layers." in key:
+                import re
+                match = re.match(r'mtp\.layers\.(\d+)\.(.*)', key)
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +294/-14; `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +11/-0
- Risk and verification: The diff ships test coverage in `tests/integration/defs/accuracy/references/gsm8k.yaml`, `tests/integration/defs/accuracy/references/mmlu.yaml`, `tests/integration/defs/accuracy/test_llm_api_pytorch.py`, `tests/unittest/_torch/thop/parallel/test_mamba2_chunk_ss_update.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #11131 - [None][feat] Nemotron H: Eagle3 support

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/11131
- Status/date: merged / 2026-02-02
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; associated commits `3ef8a4639b19`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +4/-0, 11 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +4/-0 (4 lines); hunks: -361,6 +361,10 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +4/-0 (4 lines); hunks: -361,6 +361,10 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h.py
@@ -361,6 +361,10 @@ def forward(
+        if spec_metadata is not None and spec_metadata.is_layer_capture(
+                self.layer_idx):
+            spec_metadata.maybe_capture_hidden_states(self.layer_idx,
+                                                      hidden_states, None)
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #11406 - [None][chore] Merge residual+hidden into layer norm at the end of each NemotronH MTP, and remove a % operation

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/11406
- Status/date: merged / 2026-02-11
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; associated commits `2d5ebb3fe87b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +6/-9, 36 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +6/-9 (15 lines); hunks: -665,11 +665,10 @@ def forward(; -697,9 +696,7 @@ def __init__(self,; symbols: forward, __init__, touching `forward, __init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +6/-9 (15 lines); hunks: -665,11 +665,10 @@ def forward(; -697,9 +696,7 @@ def __init__(self,; symbols: forward, __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h.py
@@ -665,11 +665,10 @@ def forward(
-            if residual is not None:
-                hidden_states = hidden_states + residual
-                residual = None
-            hidden_states = self.final_layernorm(hidden_states)
+            hidden_states, residual = self.final_layernorm(
+                hidden_states, residual)
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +6/-9
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #11273 - [None][feat] Optimize super-v3 nvfp4 for better perf

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/11273
- Status/date: merged / 2026-02-12
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; associated commits `421eb9e39c85`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 27 files, +2195/-206, 3077 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +106/-36 (142 lines); hunks: -14,7 +14,6; -23,6 +22,7; symbols: __init__, forward, _compute_shared_output, touching `__init__, forward, _compute_shared_output`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +106/-36 (142 lines); hunks: -14,7 +14,6; -23,6 +22,7; symbols: __init__, forward, _compute_shared_output
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h.py
@@ -14,7 +14,6 @@
-from typing import Dict, List, Optional
@@ -23,6 +22,7 @@
+from tensorrt_llm.logger import logger
@@ -37,7 +37,7 @@
-from ..utils import AuxStreamType, EventType
+from ..utils import AuxStreamType, EventType, Fp4QuantizedTensor
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +106/-36
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/modules/mamba/test_causal_conv1d.py`, `tests/unittest/_torch/modules/mamba/test_fuse_elementwise_ops.py`, `tests/unittest/_torch/modules/mamba/test_mamba2_metadata.py`, `tests/unittest/_torch/modules/test_fused_activation_quant.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #11405 - [TRTLLM-10329][feat] Fix weight loading for Nemotron 3 models on DGX Spark

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/11405
- Status/date: merged / 2026-02-13
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py`; associated commits `19a3031ecb0b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +21/-2, 65 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +3/-1 (4 lines); hunks: -80,7 +80,9 @@ def _split_mamba2_mixer_in_proj(w: torch.Tensor) -> torch.Tensor:; symbols: _split_mamba2_mixer_in_proj, touching `_split_mamba2_mixer_in_proj`.
- Code diff details:
  - `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +3/-1 (4 lines); hunks: -80,7 +80,9 @@ def _split_mamba2_mixer_in_proj(w: torch.Tensor) -> torch.Tensor:; symbols: _split_mamba2_mixer_in_proj
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py
@@ -80,7 +80,9 @@ def _split_mamba2_mixer_in_proj(w: torch.Tensor) -> torch.Tensor:
-                w = -torch.exp(w)
+                # Avoid extra temporaries: one fp32 cast, then in-place exp/neg.
+                w.exp_()
+                w.neg_()
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +3/-1
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py`, `tensorrt_llm/_torch/modules/fused_moe/quantization.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #11601 - [None][fix] Nemotron H fp4 and MTP

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/11601
- Status/date: merged / 2026-02-23
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; associated commits `c53b8fc2f150`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +8/-5, 62 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +2/-4 (6 lines); hunks: -281,10 +281,8 @@ def _compute_routed_output():; symbols: _compute_routed_output, touching `_compute_routed_output`; `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +1/-1 (2 lines); hunks: -124,7 +124,7 @@ def _split_mamba2_mixer_in_proj(w: torch.Tensor) -> torch.Te...; symbols: _split_mamba2_mixer_in_proj, touching `_split_mamba2_mixer_in_proj`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +2/-4 (6 lines); hunks: -281,10 +281,8 @@ def _compute_routed_output():; symbols: _compute_routed_output
  - `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +1/-1 (2 lines); hunks: -124,7 +124,7 @@ def _split_mamba2_mixer_in_proj(w: torch.Tensor) -> torch.Te...; symbols: _split_mamba2_mixer_in_proj
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h.py
@@ -281,10 +281,8 @@ def _compute_routed_output():
-            routed_hidden_states = hidden_states
-            if self.use_latent_moe:
-                routed_hidden_states = self.fc1_latent_proj(
-                    routed_hidden_states)
+            routed_hidden_states = self.fc1_latent_proj(
+                hidden_states_hp) if self.use_latent_moe else hidden_states
diff -- tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py
@@ -124,7 +124,7 @@ def _split_mamba2_mixer_in_proj(w: torch.Tensor) -> torch.Tensor:
-                        if "input_scale" in key or "weight_scale_2" in key:
+                        if "input_scale" in key or "weight_scale_2" in key or "input_quantizer" in key or "weight_quantizer" in key:
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +2/-4; `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +1/-1
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/visual_gen/test_wan.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #11807 - [None][fix] Fix nemotron super MTP crash on SM90

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/11807
- Status/date: merged / 2026-03-05
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; associated commits `517ee94938f8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +177/-16, 300 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +17/-10 (27 lines); hunks: -1,4 +1,4; -14,6 +14,7; symbols: forward, _compute_shared_output, __init__, touching `forward, _compute_shared_output, __init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +17/-10 (27 lines); hunks: -1,4 +1,4; -14,6 +14,7; symbols: forward, _compute_shared_output, __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h.py
@@ -1,4 +1,4 @@
-# SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
@@ -14,6 +14,7 @@
+from dataclasses import replace
@@ -268,7 +269,10 @@ def forward(
-        all_rank_num_tokens = attn_metadata.all_rank_num_tokens
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +17/-10
- Risk and verification: The diff ships test coverage in `tests/integration/defs/accuracy/test_llm_api_pytorch.py`, `tests/integration/test_lists/qa/llm_function_core.txt`, `tests/integration/test_lists/test-db/l0_dgx_b200.yml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #11972 - [None][feat] Mamba optimization and mixed quantization support for nemotron-h

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/11972
- Status/date: merged / 2026-03-11
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; associated commits `73fca4e0bd85`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +186/-50, 405 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +37/-5 (42 lines); hunks: -197,6 +197,19 @@ def __init__(; -206,7 +219,7 @@ def __init__(; symbols: __init__, forward, _compute_shared_output, touching `__init__, forward, _compute_shared_output`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +37/-5 (42 lines); hunks: -197,6 +197,19 @@ def __init__(; -206,7 +219,7 @@ def __init__(; symbols: __init__, forward, _compute_shared_output
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h.py
@@ -197,6 +197,19 @@ def __init__(
+        # For MIXED_PRECISION models, the global quant_config has quant_algo=MIXED_PRECISION
+        # which maps to QuantMode(0) (no quant). This would cause the MoE backend to select
+        # UnquantizedFusedMoEMethod and allocate BF16 weight buffers, causing a shape mismatch
+        # when loading NVFP4/W4A8_NVFP4_FP8 quantized expert weights.
+        # Look up the per-expert quant config from quant_config_dict and use it for create_moe.
+        moe_model_config = model_config
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +37/-5
- Risk and verification: The diff ships test coverage in `tests/unittest/api_stability/references/quant_config.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #12129 - [TRTLLM-10244][doc] Add deployment guide for Nemotron 3 Super

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/12129
- Status/date: merged / 2026-03-12
- Trace source: `git log --name-only -- <model-files>` found it through `examples/configs/curated/nemotron-3-super-throughput.yaml`, `examples/models/core/nemotron/README_nemotron_super_v3.md`; associated commits `a4e6745c24bb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +486/-1, 518 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `examples/models/core/nemotron/README_nemotron_super_v3.md` added +197/-0 (197 lines); hunks: -0,0 +1,197; `examples/configs/curated/nemotron-3-super-throughput.yaml` added +13/-0 (13 lines); hunks: -0,0 +1,13.
- Code diff details:
  - `examples/models/core/nemotron/README_nemotron_super_v3.md` added +197/-0 (197 lines); hunks: -0,0 +1,197
  - `examples/configs/curated/nemotron-3-super-throughput.yaml` added +13/-0 (13 lines); hunks: -0,0 +1,13
- Key code excerpts:

```diff
diff -- examples/models/core/nemotron/README_nemotron_super_v3.md
@@ -0,0 +1,197 @@
+# Nemotron Super V3 model
+## Table of Contents
+- [Overview](#overview)
+- [Supported Hardware](#supported-hardware)
+- [Usage](#usage)
+  - [Online serving example](#online-serving-example)
diff -- examples/configs/curated/nemotron-3-super-throughput.yaml
@@ -0,0 +1,13 @@
+max_batch_size: 512
+max_num_tokens: 2048
+tensor_parallel_size: 4
+moe_expert_parallel_size: 4
+trust_remote_code: true
+enable_attention_dp: true
```

- Extracted files (not manually reviewed):
  - docs: `examples/models/core/nemotron/README_nemotron_super_v3.md` added +197/-0; `examples/configs/curated/nemotron-3-super-throughput.yaml` added +13/-0
- Risk and verification: This is mostly docs/examples in `docs/source/deployment-guide/deployment-guide-for-nemotron-3-super-on-trtllm.md`, `docs/source/deployment-guide/index.rst`, `docs/source/models/supported-models.md`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #12215 - [None][docs] Update nemotron 3 super deployment to include tool calling and reasoning parser

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/12215
- Status/date: merged / 2026-03-17
- Trace source: `git log --name-only -- <model-files>` found it through `examples/models/core/nemotron/README_nemotron_super_v3.md`; associated commits `20fc52c82d46`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +7/-1, 36 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `examples/models/core/nemotron/README_nemotron_super_v3.md` modified +6/-0 (6 lines); hunks: -70,6 +70,8 @@ EOF; -119,6 +121,8 @@ EOF.
- Code diff details:
  - `examples/models/core/nemotron/README_nemotron_super_v3.md` modified +6/-0 (6 lines); hunks: -70,6 +70,8 @@ EOF; -119,6 +121,8 @@ EOF
- Key code excerpts:

```diff
diff -- examples/models/core/nemotron/README_nemotron_super_v3.md
@@ -70,6 +70,8 @@ EOF
+--reasoning_parser nano-v3 \
+--tool_parser qwen3_coder \
@@ -119,6 +121,8 @@ EOF
+--reasoning_parser nano-v3 \
+--tool_parser qwen3_coder \
@@ -155,6 +159,8 @@ EOF
```

- Extracted files (not manually reviewed):
  - docs: `examples/models/core/nemotron/README_nemotron_super_v3.md` modified +6/-0
- Risk and verification: This is mostly docs/examples in `docs/source/deployment-guide/deployment-guide-for-nemotron-3-super-on-trtllm.md`, `examples/models/core/nemotron/README_nemotron_super_v3.md`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #12410 - [None][feat] Fuse all_reduce with norm for nemotron_h models

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/12410
- Status/date: merged / 2026-03-24
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; associated commits `e5d843542999`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +124/-26, 287 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +117/-24 (141 lines); hunks: -31,7 +31,7; -59,6 +59,7 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +117/-24 (141 lines); hunks: -31,7 +31,7; -59,6 +59,7 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h.py
@@ -31,7 +31,7 @@
-from ..distributed import AllReduce
+from ..distributed import AllReduce, AllReduceFusionOp, AllReduceParams
@@ -59,6 +59,7 @@ def __init__(
+        reduce_output: bool = True,
@@ -76,6 +77,7 @@ def __init__(
+            reduce_output=reduce_output,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +117/-24
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_nemotron_h.py`, `tensorrt_llm/_torch/modules/mamba/mamba2_mixer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #12154 - [TRTLLM-10232][feat] Support LoRA adapter for nemotron-h models

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/12154
- Status/date: merged / 2026-04-02
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_h.py`, `tests/unittest/_torch/modules/tests_lora_modules/test_nemotron_h_lora_sanity.py`; associated commits `dbb1c8cb4fda`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +545/-44, 1048 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +83/-6 (89 lines); hunks: -29,6 +29,7; -42,6 +43,7; symbols: forward, TransformerLayer, __init__, touching `forward, TransformerLayer, __init__`; `tests/unittest/_torch/modules/tests_lora_modules/test_nemotron_h_lora_sanity.py` added +256/-0 (256 lines); hunks: -0,0 +1,256; symbols: _create_lora_adapter, _add, _layer, _get_lora_config, touching `_create_lora_adapter, _add, _layer`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +83/-6 (89 lines); hunks: -29,6 +29,7; -42,6 +43,7; symbols: forward, TransformerLayer, __init__
  - `tests/unittest/_torch/modules/tests_lora_modules/test_nemotron_h_lora_sanity.py` added +256/-0 (256 lines); hunks: -0,0 +1,256; symbols: _create_lora_adapter, _add, _layer, _get_lora_config
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h.py
@@ -29,6 +29,7 @@
+from tensorrt_llm.lora_helper import LoraConfig
@@ -42,6 +43,7 @@
+from ..peft.lora.layer import LoraLayer, LoraModuleType
@@ -85,9 +87,10 @@ def forward(
+        lora_params: dict | None = None,
-        return super().forward(hidden_states)
diff -- tests/unittest/_torch/modules/tests_lora_modules/test_nemotron_h_lora_sanity.py
@@ -0,0 +1,256 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +83/-6
  - tests: `tests/unittest/_torch/modules/tests_lora_modules/test_nemotron_h_lora_sanity.py` added +256/-0
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/modules/tests_lora_modules/test_nemotron_h_lora_sanity.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #12620 - [None][fix] Update codes to support nemotron-h corner cases

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/12620
- Status/date: merged / 2026-04-05
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; associated commits `56e6961b0a31`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +6/-5, 33 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +2/-1 (3 lines); hunks: -720,7 +720,8 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +2/-1 (3 lines); hunks: -720,7 +720,8 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h.py
@@ -720,7 +720,8 @@ def __init__(
-        if model_config.mapping.tp_size not in [1, 2, 4, 8]:
+        if (not model_config.mapping.enable_attention_dp
+                and model_config.mapping.tp_size not in [1, 2, 4, 8]):
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `cpp/tensorrt_llm/kernels/xqaDispatcher.cpp`, `tensorrt_llm/_torch/attention_backend/trtllm_gen.py`, `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #12980 - [https://nvbugs/5626259][fix] Enable nemotron-h chunk prefill test

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/12980
- Status/date: merged / 2026-04-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`; associated commits `d66abd7c7cb5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +10/-42, 78 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +10/-41 (51 lines); hunks: -415,7 +415,6 @@ def test_nemotron_h_cuda_graph_overlap_scheduler():; -427,51 +426,21 @@ def test_nemotron_h_chunked_prefill():; symbols: test_nemotron_h_cuda_graph_overlap_scheduler, test_nemotron_h_chunked_prefill, touching `test_nemotron_h_cuda_graph_overlap_scheduler, test_nemotron_h_chunked_prefill`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +10/-41 (51 lines); hunks: -415,7 +415,6 @@ def test_nemotron_h_cuda_graph_overlap_scheduler():; -427,51 +426,21 @@ def test_nemotron_h_chunked_prefill():; symbols: test_nemotron_h_cuda_graph_overlap_scheduler, test_nemotron_h_chunked_prefill
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_nemotron_h.py
@@ -415,7 +415,6 @@ def test_nemotron_h_cuda_graph_overlap_scheduler():
-@pytest.mark.skip(reason="https://nvbugs/5626259")
@@ -427,51 +426,21 @@ def test_nemotron_h_chunked_prefill():
-    sampling_config = SamplingParams(max_tokens=10,
-                                     temperature=0.0,
-                                     return_context_logits=True,
-                                     return_generation_logits=True)
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +10/-41
- Risk and verification: The diff ships test coverage in `tests/integration/test_lists/waives.txt`, `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #13160 - [None][chore] improve gemm perf for nemotron in spark

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/13160
- Status/date: merged / 2026-05-01
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; associated commits `43e3070de4d4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +56/-3, 260 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +23/-0 (23 lines); hunks: -28,6 +28,7; -62,6 +63,7 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +23/-0 (23 lines); hunks: -28,6 +28,7; -62,6 +63,7 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h.py
@@ -28,6 +28,7 @@
+from tensorrt_llm._utils import get_sm_version
@@ -62,6 +63,7 @@ def __init__(
+        use_custom_cublas_mm: bool = False,
@@ -80,6 +82,7 @@ def __init__(
+            use_custom_cublas_mm=use_custom_cublas_mm,
@@ -100,6 +103,7 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +23/-0
- Risk and verification: Runtime changes concentrate in `cpp/tensorrt_llm/thop/cublasScaledMMLut.h`, `tensorrt_llm/_torch/models/modeling_nemotron_h.py`, `tensorrt_llm/_torch/modules/mamba/mamba2_mixer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #13837 - [None][test] Add func and perf case of nemotron-3-Nano-Omni model on DGX-Spark

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/13837
- Status/date: merged / 2026-05-13
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/examples/serve/test_configs/Nemotron3_Nano_Omni_30B_NVFP4.yml`, `tests/integration/defs/examples/serve/test_configs/Nemotron3_Super_120B_NVFP4.yml`; associated commits `7b39eb1a1959`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +368/-8, 458 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/integration/defs/examples/serve/test_configs/Nemotron3_Nano_Omni_30B_NVFP4.yml` added +14/-0 (14 lines); hunks: -0,0 +1,14; `tests/integration/defs/examples/serve/test_configs/Nemotron3_Super_120B_NVFP4.yml` renamed +0/-4 (4 lines); hunks: -1,7 +1,3.
- Code diff details:
  - `tests/integration/defs/examples/serve/test_configs/Nemotron3_Nano_Omni_30B_NVFP4.yml` added +14/-0 (14 lines); hunks: -0,0 +1,14
  - `tests/integration/defs/examples/serve/test_configs/Nemotron3_Super_120B_NVFP4.yml` renamed +0/-4 (4 lines); hunks: -1,7 +1,3
- Key code excerpts:

```diff
diff -- tests/integration/defs/examples/serve/test_configs/Nemotron3_Nano_Omni_30B_NVFP4.yml
@@ -0,0 +1,14 @@
+kv_cache_config:
+  enable_block_reuse: false
+  free_gpu_memory_fraction: 0.80
+  mamba_ssm_cache_dtype: float32
+moe_config:
+  backend: CUTLASS
diff -- tests/integration/defs/examples/serve/test_configs/Nemotron3_Super_120B_NVFP4.yml
@@ -1,7 +1,3 @@
-# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-# SPDX-License-Identifier: Apache-2.0
-#
-# Config for Nemotron 3 Super 120B NVFP4 on DGX Spark (1x GB10, 128GB unified memory).
```

- Extracted files (not manually reviewed):
  - tests: `tests/integration/defs/examples/serve/test_configs/Nemotron3_Nano_Omni_30B_NVFP4.yml` added +14/-0; `tests/integration/defs/examples/serve/test_configs/Nemotron3_Super_120B_NVFP4.yml` renamed +0/-4
- Risk and verification: The diff ships test coverage in `tests/integration/defs/examples/serve/test_configs/Nemotron3_Nano_Omni_30B_NVFP4.yml`, `tests/integration/defs/examples/serve/test_configs/Nemotron3_Super_120B_NVFP4.yml`, `tests/integration/defs/examples/serve/test_serve.py`, `tests/integration/defs/perf/pytorch_model_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #13968 - [None][fix] Fix bugs related with nemotron-nas model

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/13968
- Status/date: merged / 2026-05-18
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_nas_weight_mapper.py`; associated commits `70951837cd0b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +69/-7, 119 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_nas_weight_mapper.py` added +64/-0 (64 lines); hunks: -0,0 +1,64; symbols: NemotronNasHfWeightMapper, apply_callbacks, _layer_idx_from_breakdown, _duplicate_kv_weights_for_layer, touching `NemotronNasHfWeightMapper, apply_callbacks, _layer_idx_from_breakdown`.
- Code diff details:
  - `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_nas_weight_mapper.py` added +64/-0 (64 lines); hunks: -0,0 +1,64; symbols: NemotronNasHfWeightMapper, apply_callbacks, _layer_idx_from_breakdown, _duplicate_kv_weights_for_layer
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/checkpoints/hf/nemotron_nas_weight_mapper.py
@@ -0,0 +1,64 @@
+from torch import nn
+from tensorrt_llm._torch.models.checkpoints.hf.weight_mapper import HfWeightMapper
+from tensorrt_llm._torch.models.modeling_utils import register_mapper
+@register_mapper("HF", "DeciLMForCausalLM")
+class NemotronNasHfWeightMapper(HfWeightMapper):
+    """Weight mapper for Nemotron-NAS / DeciLM.
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_nas_weight_mapper.py` added +64/-0
- Risk and verification: The diff ships test coverage in `tests/integration/test_lists/waives.txt`, `tests/unittest/llmapi/test_llm_pytorch.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #14775 - [TRTLLM-12288][feat] Support Nemotron-H nvfp4 ckpt on Hopper

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/14775
- Status/date: merged / 2026-06-01
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; associated commits `71a188ccd8c5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +745/-14, 875 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +122/-7 (129 lines); hunks: -13,7 +13,9; -31,6 +33,7; symbols: __init__, forward, _force_moe_backend_for_w4a16_on_hopper, _use_w4a16_for_nvfp4_on_hopper, touching `__init__, forward, _force_moe_backend_for_w4a16_on_hopper`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +122/-7 (129 lines); hunks: -13,7 +13,9; -31,6 +33,7; symbols: __init__, forward, _force_moe_backend_for_w4a16_on_hopper, _use_w4a16_for_nvfp4_on_hopper
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h.py
@@ -13,7 +13,9 @@
+import os
+from contextlib import contextmanager
@@ -31,6 +33,7 @@
+from tensorrt_llm.models.modeling_utils import QuantAlgo  # noqa: E402
@@ -39,7 +42,11 @@
-from ..modules.linear import Linear, TensorParallelMode
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +122/-7
- Risk and verification: The diff ships test coverage in `tests/integration/defs/accuracy/test_llm_api_pytorch.py`, `tests/integration/test_lists/test-db/l0_dgx_h100.yml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #14964 - [TRTLLM-13177][doc] Add Nemotron 3 Ultra doc

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/14964
- Status/date: merged / 2026-06-07
- Trace source: `git log --name-only -- <model-files>` found it through `docs/source/deployment-guide/deployment-guide-for-nemotron-3-on-trtllm.md`, `examples/configs/curated/nemotron-3-ultra-throughput.yaml`, `examples/models/core/nemotron/README_nemotron_super_v3.md`; associated commits `428cc3eb68ac`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +128/-18, 290 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `examples/configs/curated/nemotron-3-ultra-throughput.yaml` added +19/-0 (19 lines); hunks: -0,0 +1,19; `examples/models/core/nemotron/README_nemotron_super_v3.md` modified +1/-1 (2 lines); hunks: -200,4 +200,4 @@ Key options:; `docs/source/deployment-guide/deployment-guide-for-nemotron-3-on-trtllm.md` renamed +80/-15 (95 lines); hunks: -1,8 +1,13; -14,6 +19,13 @@ This deployment guide provides step-by-step instructions for....
- Code diff details:
  - `examples/configs/curated/nemotron-3-ultra-throughput.yaml` added +19/-0 (19 lines); hunks: -0,0 +1,19
  - `examples/models/core/nemotron/README_nemotron_super_v3.md` modified +1/-1 (2 lines); hunks: -200,4 +200,4 @@ Key options:
  - `docs/source/deployment-guide/deployment-guide-for-nemotron-3-on-trtllm.md` renamed +80/-15 (95 lines); hunks: -1,8 +1,13; -14,6 +19,13 @@ This deployment guide provides step-by-step instructions for...
- Key code excerpts:

```diff
diff -- examples/configs/curated/nemotron-3-ultra-throughput.yaml
@@ -0,0 +1,19 @@
+max_batch_size: 256
+max_num_tokens: 2048
+tensor_parallel_size: 4
+moe_expert_parallel_size: 4
+trust_remote_code: true
+enable_attention_dp: true
diff -- examples/models/core/nemotron/README_nemotron_super_v3.md
@@ -200,4 +200,4 @@ Key options:
-* For detailed deployment instructions, see the [deployment guide](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/deployment-guide/deployment-guide-for-nemotron-3-su
+* For detailed deployment instructions, see the [deployment guide](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/deployment-guide/deployment-guide-for-nemotron-3-on
diff -- docs/source/deployment-guide/deployment-guide-for-nemotron-3-on-trtllm.md
@@ -1,8 +1,13 @@
-# Deployment Guide for Nemotron v3 Super on TensorRT LLM - Blackwell & Hopper Hardware
+# Deployment Guide for Nemotron v3 (Ultra & Super) on TensorRT LLM - Blackwell & Hopper Hardware
-This deployment guide provides step-by-step instructions for running the NVIDIA Nemotron v3 Super 120B-A12B model using TensorRT LLM. Nemotron v3 Super is a hybrid architecture mo
+This deployment guide provides step-by-step instructions for running the NVIDIA Nemotron v3 family of models using TensorRT LLM. It covers two models:
```

- Extracted files (not manually reviewed):
  - docs: `examples/configs/curated/nemotron-3-ultra-throughput.yaml` added +19/-0; `examples/models/core/nemotron/README_nemotron_super_v3.md` modified +1/-1; `docs/source/deployment-guide/deployment-guide-for-nemotron-3-on-trtllm.md` renamed +80/-15
- Risk and verification: This is mostly docs/examples in `docs/source/_static/config_db.json`, `docs/source/deployment-guide/deployment-guide-for-nemotron-3-on-trtllm.md`, `docs/source/deployment-guide/index.rst`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #15294 - [https://nvbugs/6264844][fix] Fix wrong NCCL fallback in nemotron-h

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/15294
- Status/date: merged / 2026-06-24
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; associated commits `0ff7b4acba23`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +6/-0, 36 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +6/-0 (6 lines); hunks: -277,9 +277,11 @@ def _moe(name):; -488,9 +490,11 @@ def __init__(; symbols: _moe, __init__, forward, touching `_moe, __init__, forward`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +6/-0 (6 lines); hunks: -277,9 +277,11 @@ def _moe(name):; -488,9 +490,11 @@ def __init__(; symbols: _moe, __init__, forward
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h.py
@@ -277,9 +277,11 @@ def _moe(name):
+            # AllReduce needs dtype at construction to build fused MNNVL paths.
+                dtype=config.torch_dtype,
@@ -488,9 +490,11 @@ def __init__(
+            # AllReduce needs dtype at construction to build fused MNNVL paths.
+                dtype=config.torch_dtype,
@@ -717,9 +721,11 @@ def __init__(self, model_config: NemotronHModelConfig):
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +6/-0
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #15573 - [None][feat] Support update weight for nemotron-h

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/15573
- Status/date: merged / 2026-07-01
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; associated commits `f397bb00265e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +243/-32, 364 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +30/-2 (32 lines); hunks: -1,3 +1,5; -59,7 +61,6 @@ def _split_mamba2_mixer_in_proj(w: torch.Tensor) -> torch.Tensor:; symbols: _split_mamba2_mixer_in_proj, touching `_split_mamba2_mixer_in_proj`; `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +7/-2 (9 lines); hunks: -972,9 +972,14 @@ def _is_moe(bc):; symbols: _is_moe, load_weights, get_model_defaults, touching `_is_moe, load_weights, get_model_defaults`.
- Code diff details:
  - `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +30/-2 (32 lines); hunks: -1,3 +1,5; -59,7 +61,6 @@ def _split_mamba2_mixer_in_proj(w: torch.Tensor) -> torch.Tensor:; symbols: _split_mamba2_mixer_in_proj
  - `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +7/-2 (9 lines); hunks: -972,9 +972,14 @@ def _is_moe(bc):; symbols: _is_moe, load_weights, get_model_defaults
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py
@@ -1,3 +1,5 @@
+import re
@@ -59,7 +61,6 @@ def _split_mamba2_mixer_in_proj(w: torch.Tensor) -> torch.Tensor:
-                import re
@@ -126,7 +127,34 @@ def _split_mamba2_mixer_in_proj(w: torch.Tensor) -> torch.Tensor:
-                    if "up_proj" in key:
+                    # HF transformers 5.x exposes routed MoE experts as fused
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h.py
@@ -972,9 +972,14 @@ def _is_moe(bc):
-    def load_weights(self, weights: dict, weight_mapper: BaseWeightMapper):
+    def load_weights(self,
+                     weights: dict,
+                     weight_mapper: BaseWeightMapper,
+                     allow_partial_loading: bool = False):
-        super().load_weights(weights=new_weights, weight_mapper=weight_mapper)
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +30/-2; `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +7/-2
- Risk and verification: The diff ships test coverage in `tests/integration/test_lists/test-db/l0_dgx_b200.yml`, `tests/unittest/_torch/ray_orchestrator/multi_gpu/test_llm_update_weights_multi_gpu.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #15582 - [None][feat] Support Nemotron dynamic-tree MTP decoding

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/15582
- Status/date: merged / 2026-07-22
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_h.py`; associated commits `858fd17b79b2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 23 files, +1514/-80, 1979 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +2/-0 (2 lines); hunks: -1275,6 +1275,8 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +2/-0 (2 lines); hunks: -1275,6 +1275,8 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h.py
@@ -1275,6 +1275,8 @@ def forward(
+                spec_metadata=spec_metadata,
+                mamba_metadata=attn_metadata.mamba_metadata,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +2/-0
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/speculative/test_eagle3.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #16833 - [None][fix] Fix nemotron-h quant and loading config

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/16833
- Status/date: merged / 2026-07-28
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py`; associated commits `becf773b5a70`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +116/-38, 196 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +47/-5 (52 lines); hunks: -1,6 +1,8; -42,10 +44,14 @@ def _split_mamba2_mixer_in_proj(w: torch.Tensor) -> torch.Te...; symbols: _split_mamba2_mixer_in_proj, _num_rows, _duplicate_kv_weights, touching `_split_mamba2_mixer_in_proj, _num_rows, _duplicate_kv_weights`.
- Code diff details:
  - `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +47/-5 (52 lines); hunks: -1,6 +1,8; -42,10 +44,14 @@ def _split_mamba2_mixer_in_proj(w: torch.Tensor) -> torch.Te...; symbols: _split_mamba2_mixer_in_proj, _num_rows, _duplicate_kv_weights
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py
@@ -1,6 +1,8 @@
+from typing import Optional
+from torch import nn
@@ -42,10 +44,14 @@ def _split_mamba2_mixer_in_proj(w: torch.Tensor) -> torch.Tensor:
-        is_nvfp4 = self.config.quant_config.quant_algo == "NVFP4"
+        # Full in_proj out_features = concat([z, x, B, C, dt]). Only its
+        # per-output-row block scale spans this dim 0 and takes the same
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +47/-5
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_utils.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #17609 - [None][test] Nemotron-Ultra-V3 perf-sanity cases (GB300); de-enroll DeepSeek-V3.2, Kimi-K2.5 & Llama cases

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17609
- Status/date: merged / 2026-08-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/scripts/perf-sanity/aggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_nemotron-ultra-v3-fp4_50k2k_con1197_ctx16_dep4_gen1_dep8_eplb0_mtp3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_nemotron-ultra-v3-fp4_50k2k_con12_ctx1_dep4_gen6_tep4_eplb0_mtp6_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_nemotron-ultra-v3-fp4_8k64k_con1_ctx1_dep4_gen1_tep4_eplb0_mtp5_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_nemotron-ultra-v3-fp4_8k64k_con9832_ctx1_dep4_gen8_dep8_eplb0_mtp3_ccb-NIXL.yaml`; associated commits `f8c7f55b2be0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 23 files, +997/-120, 1295 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/scripts/perf-sanity/aggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml` added +155/-0 (155 lines); hunks: -0,0 +1,155; `tests/scripts/perf-sanity/disaggregated/gb300_nemotron-ultra-v3-fp4_50k2k_con1197_ctx16_dep4_gen1_dep8_eplb0_mtp3_ccb-NIXL.yaml` added +126/-0 (126 lines); hunks: -0,0 +1,126; `tests/scripts/perf-sanity/disaggregated/gb300_nemotron-ultra-v3-fp4_8k64k_con1_ctx1_dep4_gen1_tep4_eplb0_mtp5_ccb-NIXL.yaml` added +120/-0 (120 lines); hunks: -0,0 +1,120; `tests/scripts/perf-sanity/disaggregated/gb300_nemotron-ultra-v3-fp4_8k64k_con9832_ctx1_dep4_gen8_dep8_eplb0_mtp3_ccb-NIXL.yaml` added +120/-0 (120 lines); hunks: -0,0 +1,120.
- Code diff details:
  - `tests/scripts/perf-sanity/aggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml` added +155/-0 (155 lines); hunks: -0,0 +1,155
  - `tests/scripts/perf-sanity/disaggregated/gb300_nemotron-ultra-v3-fp4_50k2k_con1197_ctx16_dep4_gen1_dep8_eplb0_mtp3_ccb-NIXL.yaml` added +126/-0 (126 lines); hunks: -0,0 +1,126
  - `tests/scripts/perf-sanity/disaggregated/gb300_nemotron-ultra-v3-fp4_8k64k_con1_ctx1_dep4_gen1_tep4_eplb0_mtp5_ccb-NIXL.yaml` added +120/-0 (120 lines); hunks: -0,0 +1,120
  - `tests/scripts/perf-sanity/disaggregated/gb300_nemotron-ultra-v3-fp4_8k64k_con9832_ctx1_dep4_gen8_dep8_eplb0_mtp3_ccb-NIXL.yaml` added +120/-0 (120 lines); hunks: -0,0 +1,120
  - `tests/scripts/perf-sanity/disaggregated/gb300_nemotron-ultra-v3-fp4_50k2k_con12_ctx1_dep4_gen6_tep4_eplb0_mtp6_ccb-NIXL.yaml` added +118/-0 (118 lines); hunks: -0,0 +1,118
- Key code excerpts:

```diff
diff -- tests/scripts/perf-sanity/aggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml
@@ -0,0 +1,155 @@
+# Nemotron-Ultra-V3 (mixed NVFP4/FP8) — aggregated 50k/2k perf-sanity points on GB300.
+# All three run on 4 GPUs as a single trtllm-serve instance (prefill+decode colocated).
+#
+#   con1   TEP4 bs1   MTP6      81.0 tok/s/GPU   498.0 tok/s/user   min latency
+#   con128 DEP4 bs32  MTP3     508.2 tok/s/GPU    19.7 tok/s/user   balanced
+#   con512 DEP4 bs128 MTP-off  539.6 tok/s/GPU     5.6 tok/s/user   max throughput
diff -- tests/scripts/perf-sanity/disaggregated/gb300_nemotron-ultra-v3-fp4_50k2k_con1197_ctx16_dep4_gen1_dep8_eplb0_mtp3_ccb-NIXL.yaml
@@ -0,0 +1,126 @@
+# Nemotron-Ultra-V3 (mixed NVFP4 weights + FP8 KV + fp16 Mamba cache),
+# disaggregated E2E, 50K ISL / 2K OSL. MAX-THROUGHPUT point.
+# Measured on GB300 NVL72 (72 GPUs = 16 ctx x DEP4 + 1 gen x DEP8):
+#   concurrency 1197, out_tps 38904, tps/gpu 540.3, TPOT 24.69 ms (40 tok/s/user), TTFT 11.46 s.
+# CI enrolls this point as ctx_only ONLY (the 72-GPU / 18-node e2e + gen_only
+# topology is intentionally not created); the aggr ctx_only id reads
diff -- tests/scripts/perf-sanity/disaggregated/gb300_nemotron-ultra-v3-fp4_8k64k_con1_ctx1_dep4_gen1_tep4_eplb0_mtp5_ccb-NIXL.yaml
@@ -0,0 +1,120 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/scripts/perf-sanity/aggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml` added +155/-0; `tests/scripts/perf-sanity/disaggregated/gb300_nemotron-ultra-v3-fp4_50k2k_con1197_ctx16_dep4_gen1_dep8_eplb0_mtp3_ccb-NIXL.yaml` added +126/-0; `tests/scripts/perf-sanity/disaggregated/gb300_nemotron-ultra-v3-fp4_8k64k_con1_ctx1_dep4_gen1_tep4_eplb0_mtp5_ccb-NIXL.yaml` added +120/-0; `tests/scripts/perf-sanity/disaggregated/gb300_nemotron-ultra-v3-fp4_8k64k_con9832_ctx1_dep4_gen8_dep8_eplb0_mtp3_ccb-NIXL.yaml` added +120/-0; `tests/scripts/perf-sanity/disaggregated/gb300_nemotron-ultra-v3-fp4_50k2k_con12_ctx1_dep4_gen6_tep4_eplb0_mtp6_ccb-NIXL.yaml` added +118/-0
- Risk and verification: The diff ships test coverage in `tests/integration/defs/perf/_model_paths.py`, `tests/integration/test_lists/test-db/l0_b200_multi_gpus_perf_sanity.yml`, `tests/integration/test_lists/test-db/l0_gb200_multi_gpus_perf_sanity.yml`, `tests/integration/test_lists/test-db/l0_gb200_multi_nodes_perf_sanity_ctx1_node1_gpu4_gen1_node2_gpu8.yml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17601 - [TRTLLM-15100][test] Prune Nemotron-H functional and un…

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17601
- Status/date: merged / 2026-08-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`; associated commits `2c8522ef0479`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +92/-403, 641 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +82/-311 (393 lines); hunks: -13,19 +13,17; -38,7 +36,8 @@ def create_nemotron_h_llm(model_folder,; symbols: get_logprobs, extract_prefill_logprobs, extract_decode_logprobs, create_nemotron_h_llm, touching `get_logprobs, extract_prefill_logprobs, extract_decode_logprobs`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +82/-311 (393 lines); hunks: -13,19 +13,17; -38,7 +36,8 @@ def create_nemotron_h_llm(model_folder,; symbols: get_logprobs, extract_prefill_logprobs, extract_decode_logprobs, create_nemotron_h_llm
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_nemotron_h.py
@@ -13,19 +13,17 @@
-    assert index.device == raw_probs.device, f"index and raw_probs should be on the same device, but got index location: {index.device}, raw_probs location: {raw_probs.device}"
+    assert index.device == raw_probs.device, (
+        "index and raw_probs should be on the same device, "
+        f"but got index location: {index.device}, raw_probs location: {raw_probs.device}"
+    )
-def extract_prefill_logprobs(result: RequestOutput) -> torch.Tensor:
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +82/-311
- Risk and verification: The diff ships test coverage in `tests/integration/defs/accuracy/references/gsm8k.yaml`, `tests/integration/defs/accuracy/references/mmlu.yaml`, `tests/integration/defs/accuracy/test_llm_api_autodeploy.py`, `tests/integration/defs/test_e2e.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17858 - [TRTLLM-15040][test] Prune legacy Llama and Nemotron tests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17858
- Status/date: merged / 2026-09-02
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_nemotron_nas.py`; associated commits `1ed2928d3da7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 62 files, +452/-3589, 5061 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_nemotron_nas.py` removed +0/-525 (525 lines); hunks: -1,525 +0,0; symbols: Scenario, __repr__, reduce_nemotron_nas_config, TestNemotronNAS, touching `Scenario, __repr__, reduce_nemotron_nas_config`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_nemotron_nas.py` removed +0/-525 (525 lines); hunks: -1,525 +0,0; symbols: Scenario, __repr__, reduce_nemotron_nas_config, TestNemotronNAS
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_nemotron_nas.py
@@ -1,525 +0,0 @@
-import unittest
-from copy import deepcopy
-from dataclasses import dataclass
-from typing import Any
-import torch
-import transformers
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_nemotron_nas.py` removed +0/-525
- Risk and verification: The diff ships test coverage in `tests/integration/defs/.test_durations`, `tests/integration/defs/.test_durations_aws_dfw`, `tests/integration/defs/accuracy/references/SlimPajama-6B.yaml`, `tests/integration/defs/accuracy/references/cnn_dailymail.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #18888 - [TRTLLM-15936][fix] Enable breakable prefill CUDA graphs (BCG) for Nemotron-H hybrid models

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/18888
- Status/date: merged / 2026-09-14
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`; associated commits `fa9813cc4d1d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +440/-43, 602 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +188/-2 (190 lines); hunks: -1,12 +1,14; -216,3 +218,187 @@ def test_nemotron_h_chunked_prefill():; symbols: test_nemotron_h_chunked_prefill, _first_step_logprobs, _assert_mixed_batch_overlap, _run_nemotron_h_prefill_backend, touching `test_nemotron_h_chunked_prefill, _first_step_logprobs, _assert_mixed_batch_overlap`; `tensorrt_llm/_torch/modules/mamba/mamba2_mixer.py` modified +231/-41 (272 lines); hunks: -15,6 +15,8; -30,7 +32,10; symbols: _extract_mamba2_extra_attrs, mamba2_custom_op_inplace, _flashinfer_selective_state_update_op, _, touching `_extract_mamba2_extra_attrs, mamba2_custom_op_inplace, _flashinfer_selective_state_update_op`; `tensorrt_llm/_torch/compilation/utils.py` modified +15/-0 (15 lines); hunks: -201,6 +201,21 @@ def inplace_info():; symbols: inplace_info, touching `inplace_info`; `tensorrt_llm/_torch/compilation/piecewise_optimizer.py` modified +1/-0 (1 lines); hunks: -26,6 +26,7 @@ def _piecewise_boundary_ops():; symbols: _piecewise_boundary_ops, touching `_piecewise_boundary_ops`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +188/-2 (190 lines); hunks: -1,12 +1,14; -216,3 +218,187 @@ def test_nemotron_h_chunked_prefill():; symbols: test_nemotron_h_chunked_prefill, _first_step_logprobs, _assert_mixed_batch_overlap, _run_nemotron_h_prefill_backend
  - `tensorrt_llm/_torch/modules/mamba/mamba2_mixer.py` modified +231/-41 (272 lines); hunks: -15,6 +15,8; -30,7 +32,10; symbols: _extract_mamba2_extra_attrs, mamba2_custom_op_inplace, _flashinfer_selective_state_update_op, _
  - `tensorrt_llm/_torch/compilation/utils.py` modified +15/-0 (15 lines); hunks: -201,6 +201,21 @@ def inplace_info():; symbols: inplace_info
  - `tensorrt_llm/_torch/compilation/piecewise_optimizer.py` modified +1/-0 (1 lines); hunks: -26,6 +26,7 @@ def _piecewise_boundary_ops():; symbols: _piecewise_boundary_ops
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_nemotron_h.py
@@ -1,12 +1,14 @@
-from utils.util import skip_fp8_pre_ada, skip_gpu_memory_less_than
+from utils.util import (skip_fp8_pre_ada, skip_gpu_memory_less_than,
+                        skip_single_gpu)
-from tensorrt_llm.llmapi.llm_args import CudaGraphConfig, LoadFormat
+from tensorrt_llm.llmapi.llm_args import (CudaGraphConfig, LoadFormat,
+                                          PrefillCudaGraphBackend)
diff -- tensorrt_llm/_torch/modules/mamba/mamba2_mixer.py
@@ -15,6 +15,8 @@
+import weakref
+from typing import Optional
@@ -30,7 +32,10 @@
+from ...pyexecutor.breakable_cuda_graph import (eager_on_graph,
+                                                is_in_breakable_cuda_graph)
+from ...utils import get_model_extra_attrs, is_torch_compiling
diff -- tensorrt_llm/_torch/compilation/utils.py
@@ -201,6 +201,21 @@ def inplace_info():
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +188/-2
  - runtime: `tensorrt_llm/_torch/modules/mamba/mamba2_mixer.py` modified +231/-41; `tensorrt_llm/_torch/compilation/utils.py` modified +15/-0; `tensorrt_llm/_torch/compilation/piecewise_optimizer.py` modified +1/-0
- Risk and verification: The diff ships test coverage in `tests/integration/test_lists/test-db/l0_dgx_h100.yml`, `tests/integration/test_lists/test-db/l0_h100.yml`, `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19168 - [https://nvbugs/6708111][fix] Load Nemotron-H saved by transformers>=5.13

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19168
- Status/date: merged / 2026-09-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_nemotron_h_layer_vocabulary.py`; associated commits `df569f4bbe90`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +176/-12, 243 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_nemotron_h_layer_vocabulary.py` added +89/-0 (89 lines); hunks: -0,0 +1,89; symbols: _load, TestLoader, test_renamed_checkpoint_regains_its_pattern, test_parsable_checkpoint_keeps_its_own_result, touching `_load, TestLoader, test_renamed_checkpoint_regains_its_pattern`; `tensorrt_llm/tokenizer/tokenizer.py` modified +9/-5 (14 lines); hunks: -299,18 +299,22 @@ def from_pretrained(cls, pretrained_model_dir: str, **kwar...; symbols: from_pretrained, touching `from_pretrained`; `tensorrt_llm/_torch/pyexecutor/config_utils.py` modified +65/-2 (67 lines); hunks: -797,6 +797,49 @@ def __getitem__(self, key):; -946,8 +989,28 @@ def load_pretrained_config(model_name_or_path: str,; symbols: __getitem__, nemotron_h_legacy_layer_types, match_nemotron_h_layer_types, load_pretrained_config, touching `__getitem__, nemotron_h_legacy_layer_types, match_nemotron_h_layer_types`; `tensorrt_llm/_torch/speculative/utils.py` modified +13/-5 (18 lines); hunks: -14,6 +14,7; -259,23 +260,30 @@ def _merge_mtp_fields_from_speculative_model(spec_config,; symbols: _merge_mtp_fields_from_speculative_model, touching `_merge_mtp_fields_from_speculative_model`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_nemotron_h_layer_vocabulary.py` added +89/-0 (89 lines); hunks: -0,0 +1,89; symbols: _load, TestLoader, test_renamed_checkpoint_regains_its_pattern, test_parsable_checkpoint_keeps_its_own_result
  - `tensorrt_llm/tokenizer/tokenizer.py` modified +9/-5 (14 lines); hunks: -299,18 +299,22 @@ def from_pretrained(cls, pretrained_model_dir: str, **kwar...; symbols: from_pretrained
  - `tensorrt_llm/_torch/pyexecutor/config_utils.py` modified +65/-2 (67 lines); hunks: -797,6 +797,49 @@ def __getitem__(self, key):; -946,8 +989,28 @@ def load_pretrained_config(model_name_or_path: str,; symbols: __getitem__, nemotron_h_legacy_layer_types, match_nemotron_h_layer_types, load_pretrained_config
  - `tensorrt_llm/_torch/speculative/utils.py` modified +13/-5 (18 lines); hunks: -14,6 +14,7; -259,23 +260,30 @@ def _merge_mtp_fields_from_speculative_model(spec_config,; symbols: _merge_mtp_fields_from_speculative_model
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_nemotron_h_layer_vocabulary.py
@@ -0,0 +1,89 @@
+# SPDX-License-Identifier: Apache-2.0
+# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+"""Nemotron-H layer-vocabulary compatibility.
+transformers 5.13 renamed the per-layer vocabulary and stopped serializing
+``hybrid_override_pattern``, so a checkpoint re-saved under a newer transformers
+cannot be parsed by the pinned one. The pattern drives layer counts and the
diff -- tensorrt_llm/tokenizer/tokenizer.py
@@ -299,18 +299,22 @@ def from_pretrained(cls, pretrained_model_dir: str, **kwargs):
-            # Two transformers 5.x regressions for model_types not registered
-            # in CONFIG_MAPPING_NAMES. PreTrainedTokenizerFast reads
-            # tokenizer.json directly and skips AutoConfig, so it sidesteps
-            # both:
+            # Three transformers 5.x regressions for model_types not
+            # registered in CONFIG_MAPPING_NAMES. PreTrainedTokenizerFast reads
diff -- tensorrt_llm/_torch/pyexecutor/config_utils.py
@@ -797,6 +797,49 @@ def __getitem__(self, key):
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_nemotron_h_layer_vocabulary.py` added +89/-0
  - runtime: `tensorrt_llm/tokenizer/tokenizer.py` modified +9/-5; `tensorrt_llm/_torch/pyexecutor/config_utils.py` modified +65/-2; `tensorrt_llm/_torch/speculative/utils.py` modified +13/-5
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/modeling/test_nemotron_h_layer_vocabulary.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19146 - [None][chore] Name the Nemotron multimodal module for the family it serves instead of one of its three models

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19146
- Status/date: merged / 2026-09-17
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py`, `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`, `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py`, `tests/unittest/_torch/modeling/test_nemotron_h_multimodal_preprocessing.py`, `tests/unittest/_torch/multimodal/test_nemotron_h_multimodal_encoder_groups.py`; associated commits `64e3b82cceae`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +162/-147, 1034 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py` renamed +49/-41 (90 lines); hunks: -15,15 +15,15; -71,17 +71,17 @@ def _make_minimal_nano_model_config():; symbols: _make_minimal_nano_model_config, test_nemotron_nano_registers_native_multimodal_epd_components, advertises, _assert_nano_video_handoff, touching `_make_minimal_nano_model_config, test_nemotron_nano_registers_native_multimodal_epd_components, advertises`; `tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py` renamed +45/-43 (88 lines); hunks: -585,7 +585,7 @@ def _normalize_vision_weights(weights: Mapping[str, torch.Te...; -906,7 +906,7 @@ def forward(; symbols: _normalize_vision_weights, NanoV2VLVisionEncoder, NemotronHVisionEncoder, __init__, touching `_normalize_vision_weights, NanoV2VLVisionEncoder, NemotronHVisionEncoder`; `tests/unittest/_torch/modeling/test_nemotron_h_multimodal_preprocessing.py` renamed +42/-38 (80 lines); hunks: -1,5 +1,5; -13,13 +13,13; symbols: test_compute_params_raises_on_unconvergeable, _make_processor, _make_nano_processor, touching `test_compute_params_raises_on_unconvergeable, _make_processor, _make_nano_processor`; `tests/unittest/_torch/multimodal/test_nemotron_h_multimodal_encoder_groups.py` renamed +5/-5 (10 lines); hunks: -1,6 +1,6; -14,7 +14,7; symbols: _marker_tensor, _model_with_stubs, _vision, touching `_marker_tensor, _model_with_stubs, _vision`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py` renamed +49/-41 (90 lines); hunks: -15,15 +15,15; -71,17 +71,17 @@ def _make_minimal_nano_model_config():; symbols: _make_minimal_nano_model_config, test_nemotron_nano_registers_native_multimodal_epd_components, advertises, _assert_nano_video_handoff
  - `tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py` renamed +45/-43 (88 lines); hunks: -585,7 +585,7 @@ def _normalize_vision_weights(weights: Mapping[str, torch.Te...; -906,7 +906,7 @@ def forward(; symbols: _normalize_vision_weights, NanoV2VLVisionEncoder, NemotronHVisionEncoder, __init__
  - `tests/unittest/_torch/modeling/test_nemotron_h_multimodal_preprocessing.py` renamed +42/-38 (80 lines); hunks: -1,5 +1,5; -13,13 +13,13; symbols: test_compute_params_raises_on_unconvergeable, _make_processor, _make_nano_processor
  - `tests/unittest/_torch/multimodal/test_nemotron_h_multimodal_encoder_groups.py` renamed +5/-5 (10 lines); hunks: -1,6 +1,6; -14,7 +14,7; symbols: _marker_tensor, _model_with_stubs, _vision
  - `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +1/-1 (2 lines); hunks: -25,7 +25,7 @@ def get_logprobs(token_ids: torch.Tensor, logits: torch.Tensor...; symbols: get_logprobs, extract_decode_logprobs
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py
@@ -15,15 +15,15 @@
-from tensorrt_llm._torch.models import modeling_nemotron_nano as nemotron_nano
+from tensorrt_llm._torch.models import modeling_nemotron_h_multimodal as nemotron_h_multimodal
-from tensorrt_llm._torch.models.modeling_nemotron_nano import (
-    NanoV2VLInputProcessor,
-    NanoV2VLMultimodalEncoder,
-    NanoV2VLVisionEncoder,
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py
@@ -585,7 +585,7 @@ def _normalize_vision_weights(weights: Mapping[str, torch.Tensor]) -> Dict[str,
-class NanoV2VLVisionEncoder(transformers.PreTrainedModel):
+class NemotronHVisionEncoder(transformers.PreTrainedModel):
@@ -906,7 +906,7 @@ def forward(
-                    "NanoV2VLVisionEncoder expects exactly one of image / video "
+                    "NemotronHVisionEncoder expects exactly one of image / video "
@@ -1076,13 +1076,13 @@ def _video_tubelet_geometry(self, t: int, T: int, ih: int, iw: int) -> Tuple[int
diff -- tests/unittest/_torch/modeling/test_nemotron_h_multimodal_preprocessing.py
@@ -1,5 +1,5 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py` renamed +49/-41; `tests/unittest/_torch/modeling/test_nemotron_h_multimodal_preprocessing.py` renamed +42/-38; `tests/unittest/_torch/multimodal/test_nemotron_h_multimodal_encoder_groups.py` renamed +5/-5; `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +1/-1
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py` renamed +45/-43
- Risk and verification: The diff ships test coverage in `tests/integration/defs/.test_durations`, `tests/integration/test_lists/test-db/l0_l40s.yml`, `tests/integration/test_lists/waives.txt`, `tests/unittest/_torch/executor/kv_cache/test_mamba_cache_manager.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19340 - [None][test] Add nemotron_3.5_lightning_30b_nvfp4 and nemotron_3.5_lightning_30b_bf16 func and perf cases on Spark

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19340
- Status/date: merged / 2026-09-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/examples/serve/test_configs/Nemotron35_Lightning_30B.yml`; associated commits `55f7eca86161`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +272/-76, 459 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/integration/defs/examples/serve/test_configs/Nemotron35_Lightning_30B.yml` added +21/-0 (21 lines); hunks: -0,0 +1,21.
- Code diff details:
  - `tests/integration/defs/examples/serve/test_configs/Nemotron35_Lightning_30B.yml` added +21/-0 (21 lines); hunks: -0,0 +1,21
- Key code excerpts:

```diff
diff -- tests/integration/defs/examples/serve/test_configs/Nemotron35_Lightning_30B.yml
@@ -0,0 +1,21 @@
+kv_cache_config:
+  dtype: fp8
+  enable_block_reuse: false
+  mamba_state_config:
+     periodic_snapshot_interval: 8192
+  free_gpu_memory_fraction: 0.8
```

- Extracted files (not manually reviewed):
  - tests: `tests/integration/defs/examples/serve/test_configs/Nemotron35_Lightning_30B.yml` added +21/-0
- Risk and verification: The diff ships test coverage in `tests/integration/defs/accuracy/test_llm_api_pytorch.py`, `tests/integration/defs/examples/serve/test_configs/Nemotron35_Lightning_30B.yml`, `tests/integration/defs/examples/serve/test_serve.py`, `tests/integration/defs/perf/_model_paths.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19335 - [https://nvbugs/6777501][fix] Fix nemotron breakable cuda graph test parity check

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19335
- Status/date: merged / 2026-09-20
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`; associated commits `e1e562d3e63d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +39/-17, 112 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +39/-12 (51 lines); hunks: -229,14 +229,22 @@ def test_nemotron_h_chunked_prefill():; -322,7 +330,7 @@ def _run_nemotron_h_prefill_backend(backend: PrefillCudaGrap...; symbols: test_nemotron_h_chunked_prefill, _run_nemotron_h_prefill_backend, test_nemotron_h_breakable_prefill_cuda_graph, touching `test_nemotron_h_chunked_prefill, _run_nemotron_h_prefill_backend, test_nemotron_h_breakable_prefill_cuda_graph`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +39/-12 (51 lines); hunks: -229,14 +229,22 @@ def test_nemotron_h_chunked_prefill():; -322,7 +330,7 @@ def _run_nemotron_h_prefill_backend(backend: PrefillCudaGrap...; symbols: test_nemotron_h_chunked_prefill, _run_nemotron_h_prefill_backend, test_nemotron_h_breakable_prefill_cuda_graph
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_nemotron_h.py
@@ -229,14 +229,22 @@ def test_nemotron_h_chunked_prefill():
+# Every prompt repeats one trained token. Ids 0-513 of the Nemotron-3 vocab are
+# added control tokens, most of them untrained <SPECIAL_n> placeholders; a prompt
+# built from one (the Qwen3.5 parity test's ids 23 and 31, which are ordinary
+# BPE tokens there) gives a flat next-token distribution whose leading
+# candidates tie within run-to-run noise (https://nvbugs/6777501). Id 17 is the
+# trained </tool_response> token. NemotronH disables KV block reuse by default,
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +39/-12
- Risk and verification: The diff ships test coverage in `tests/integration/test_lists/waives.txt`, `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19151 - [TRTLLM-15820][feat] Expose Nemotron-H VL LoRA configuration hook

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19151
- Status/date: merged / 2026-09-22
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py`, `tests/unittest/_torch/modules/tests_lora_modules/nemotron_h_lora_utils.py`, `tests/unittest/_torch/modules/tests_lora_modules/test_nemotron35_vl_lora_adapter.py`, `tests/unittest/_torch/modules/tests_lora_modules/test_nemotron_h_lora_sanity.py`; associated commits `c7b96cda9b86`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +646/-84, 789 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py` modified +10/-0 (10 lines); hunks: -55,6 +55,7; -2954,6 +2955,15 @@ def post_config(self):; symbols: post_config, lora_config, _build_evs_adjusted_context_ids, touching `post_config, lora_config, _build_evs_adjusted_context_ids`; `tests/unittest/_torch/modules/tests_lora_modules/nemotron_h_lora_utils.py` added +320/-0 (320 lines); hunks: -0,0 +1,320; symbols: read_llm_config, layer_plan, projection_dims, _projections_for, touching `read_llm_config, layer_plan, projection_dims`; `tests/unittest/_torch/modules/tests_lora_modules/test_nemotron35_vl_lora_adapter.py` added +296/-0 (296 lines); hunks: -0,0 +1,296; symbols: mini_checkpoint, test_read_llm_config_unwraps_the_vl_nesting, test_read_llm_config_accepts_a_flat_text_only_config, test_layer_plan_accepts_both_spellings, touching `mini_checkpoint, test_read_llm_config_unwraps_the_vl_nesting, test_read_llm_config_accepts_a_flat_text_only_config`; `tests/unittest/_torch/modules/tests_lora_modules/test_nemotron_h_lora_sanity.py` modified +11/-84 (95 lines); hunks: -14,99 +14,22; -139,7 +62,9 @@ def _run_generate(self, llm, lora_dir, prompts):; symbols: _create_lora_adapter, _add, _layer, _get_lora_config, touching `_create_lora_adapter, _add, _layer`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py` modified +10/-0 (10 lines); hunks: -55,6 +55,7; -2954,6 +2955,15 @@ def post_config(self):; symbols: post_config, lora_config, _build_evs_adjusted_context_ids
  - `tests/unittest/_torch/modules/tests_lora_modules/nemotron_h_lora_utils.py` added +320/-0 (320 lines); hunks: -0,0 +1,320; symbols: read_llm_config, layer_plan, projection_dims, _projections_for
  - `tests/unittest/_torch/modules/tests_lora_modules/test_nemotron35_vl_lora_adapter.py` added +296/-0 (296 lines); hunks: -0,0 +1,296; symbols: mini_checkpoint, test_read_llm_config_unwraps_the_vl_nesting, test_read_llm_config_accepts_a_flat_text_only_config, test_layer_plan_accepts_both_spellings
  - `tests/unittest/_torch/modules/tests_lora_modules/test_nemotron_h_lora_sanity.py` modified +11/-84 (95 lines); hunks: -14,99 +14,22; -139,7 +62,9 @@ def _run_generate(self, llm, lora_dir, prompts):; symbols: _create_lora_adapter, _add, _layer, _get_lora_config
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py
@@ -55,6 +55,7 @@
+from ..peft.lora.config import LoraConfig
@@ -2954,6 +2955,15 @@ def post_config(self):
+    @classmethod
+    def lora_config(cls, model_dir: str) -> LoraConfig:
+        """Return the decoder's LoRA target configuration.
+        Callers supply adapter paths and capacity through this configuration
diff -- tests/unittest/_torch/modules/tests_lora_modules/nemotron_h_lora_utils.py
@@ -0,0 +1,320 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tests/unittest/_torch/modules/tests_lora_modules/test_nemotron35_vl_lora_adapter.py
@@ -0,0 +1,296 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py` modified +10/-0
  - tests: `tests/unittest/_torch/modules/tests_lora_modules/nemotron_h_lora_utils.py` added +320/-0; `tests/unittest/_torch/modules/tests_lora_modules/test_nemotron35_vl_lora_adapter.py` added +296/-0; `tests/unittest/_torch/modules/tests_lora_modules/test_nemotron_h_lora_sanity.py` modified +11/-84
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/modules/tests_lora_modules/nemotron_h_lora_utils.py`, `tests/unittest/_torch/modules/tests_lora_modules/test_nemotron35_vl_lora_adapter.py`, `tests/unittest/_torch/modules/tests_lora_modules/test_nemotron_h_lora_sanity.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19558 - [None][fix] Fix quantized MTP head loading for Nemotron H

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19558
- Status/date: merged / 2026-09-26
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_h.py`, `tests/unittest/_torch/modeling/test_modeling_nemotron_h_moe_quant.py`; associated commits `923c24fdd0be`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +174/-26, 360 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +65/-18 (83 lines); hunks: -83,6 +83,18 @@ def _get_layer_moe_param(config, layer_idx: int, param_name:...; -171,12 +183,19 @@ def __init__(; symbols: _get_layer_moe_param, _remap_hf_quant_module_name, MLPLayer, __init__, touching `_get_layer_moe_param, _remap_hf_quant_module_name, MLPLayer`; `tests/unittest/_torch/modeling/test_modeling_nemotron_h_moe_quant.py` modified +108/-8 (116 lines); hunks: -16,11 +16,16; -144,10 +149,71 @@ def fake_create_moe(**kwargs):; symbols: fake_create_moe, test_nemotron_h_mtp_overrides_quant_and_inherits_moe_backend, test_nemotron_h_moe_uses_module_prefix_for_mtp_sublayer_quant_config, test_remap_hf_quant_module_name, touching `fake_create_moe, test_nemotron_h_mtp_overrides_quant_and_inherits_moe_backend, test_nemotron_h_moe_uses_module_prefix_for_mtp_sublayer_quant_config`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +65/-18 (83 lines); hunks: -83,6 +83,18 @@ def _get_layer_moe_param(config, layer_idx: int, param_name:...; -171,12 +183,19 @@ def __init__(; symbols: _get_layer_moe_param, _remap_hf_quant_module_name, MLPLayer, __init__
  - `tests/unittest/_torch/modeling/test_modeling_nemotron_h_moe_quant.py` modified +108/-8 (116 lines); hunks: -16,11 +16,16; -144,10 +149,71 @@ def fake_create_moe(**kwargs):; symbols: fake_create_moe, test_nemotron_h_mtp_overrides_quant_and_inherits_moe_backend, test_nemotron_h_moe_uses_module_prefix_for_mtp_sublayer_quant_config, test_remap_hf_quant_module_name
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h.py
@@ -83,6 +83,18 @@ def _get_layer_moe_param(config, layer_idx: int, param_name: str):
+def _remap_hf_quant_module_name(name: str, num_hidden_layers: int) -> str:
+    """Map an HF-checkpoint module name or glob onto the TRT-LLM module tree.
+    """
+    name = re.sub(r"(model\.layers\.)?backbone", "model", name)
+    mtp_root = f"model.layers.{num_hidden_layers}"
+    if name in ("mtp", "mtp*", "mtp.*"):
diff -- tests/unittest/_torch/modeling/test_modeling_nemotron_h_moe_quant.py
@@ -16,11 +16,16 @@
+import pytest
-from tensorrt_llm._torch.models.modeling_nemotron_h import NemotronHMOE, NemotronHMTP
+from tensorrt_llm._torch.models.modeling_nemotron_h import (
+    NemotronHMOE,
+    NemotronHMTP,
+    _remap_hf_quant_module_name,
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +65/-18
  - tests: `tests/unittest/_torch/modeling/test_modeling_nemotron_h_moe_quant.py` modified +108/-8
- Risk and verification: The diff ships test coverage in `tests/integration/test_lists/waives.txt`, `tests/unittest/_torch/modeling/test_modeling_nemotron_h_moe_quant.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19648 - [TRTLLM-15824][feat] Enable EVS for Nemotron Super 3.5 VL

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19648
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py`, `tests/unittest/_torch/modeling/test_nemotron_h_multimodal_preprocessing.py`; associated commits `313c4858e4a5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +239/-9, 323 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_nemotron_h_multimodal_preprocessing.py` modified +199/-0 (199 lines); hunks: -11,8 +11,10; -1294,6 +1296,203 @@ def test_placeholder_count_matches_tubelets(self, num_se...; symbols: test_placeholder_count_matches_tubelets, TestEvsVideoContextTokenId, _make_model, test_processor_and_model_resolve_same_video_id, touching `test_placeholder_count_matches_tubelets, TestEvsVideoContextTokenId, _make_model`; `tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py` modified +40/-9 (49 lines); hunks: -65,6 +65,7; -90,6 +91,14; symbols: _resolve_video_context_token_id, _compute_aspect_preserving_size, __init__, touching `_resolve_video_context_token_id, _compute_aspect_preserving_size, __init__`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_nemotron_h_multimodal_preprocessing.py` modified +199/-0 (199 lines); hunks: -11,8 +11,10; -1294,6 +1296,203 @@ def test_placeholder_count_matches_tubelets(self, num_se...; symbols: test_placeholder_count_matches_tubelets, TestEvsVideoContextTokenId, _make_model, test_processor_and_model_resolve_same_video_id
  - `tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py` modified +40/-9 (49 lines); hunks: -65,6 +65,7; -90,6 +91,14; symbols: _resolve_video_context_token_id, _compute_aspect_preserving_size, __init__
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_nemotron_h_multimodal_preprocessing.py
@@ -11,8 +11,10 @@
+import transformers
+from tensorrt_llm._torch.models.modeling_multimodal_utils import fuse_input_embeds
@@ -1294,6 +1296,203 @@ def test_placeholder_count_matches_tubelets(self, num_seps):
+class TestEvsVideoContextTokenId:
+    @staticmethod
+    def _make_model(video_context_token_id: int | None) -> NemotronHMultimodalModel:
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py
@@ -65,6 +65,7 @@
+    filter_mm_token_from_input_ids,
@@ -90,6 +91,14 @@
+def _resolve_video_context_token_id(config: transformers.PretrainedConfig) -> int:
+    """Resolve the internal marker replaced by image tokens during EVS merge."""
+    token_id = getattr(config, "video_context_token_id", None)
+    # Tokenizer IDs are nonnegative. This marker stays in evs_ids and is
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_nemotron_h_multimodal_preprocessing.py` modified +199/-0
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py` modified +40/-9
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/modeling/test_nemotron_h_multimodal_preprocessing.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19741 - [https://nvbugs/6625695][fix] Compare teacher-forced logits in the Nemotron VL video batch-equivalence test

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19741
- Status/date: merged / 2026-10-01
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py`; associated commits `de1d696889ae`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +89/-55, 186 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py` modified +89/-54 (143 lines); hunks: -40,13 +40,14; -576,74 +577,108 @@ def _build_inputs(prompts_subset, media_subset):; symbols: _build_inputs, _ForceTokenScript, __init__, __call__, touching `_build_inputs, _ForceTokenScript, __init__`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py` modified +89/-54 (143 lines); hunks: -40,13 +40,14; -576,74 +577,108 @@ def _build_inputs(prompts_subset, media_subset):; symbols: _build_inputs, _ForceTokenScript, __init__, __call__
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py
@@ -40,13 +40,14 @@
+from tensorrt_llm.llmapi.llm import RequestOutput
-from tensorrt_llm.sampling_params import SamplingParams
+from tensorrt_llm.sampling_params import LogitsProcessor, SamplingParams
@@ -576,74 +577,108 @@ def _build_inputs(prompts_subset, media_subset):
+class _ForceTokenScript(LogitsProcessor):
+    """Force greedy decoding onto `script`, leaving all other logits untouched.
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py` modified +89/-54
- Risk and verification: The diff ships test coverage in `tests/integration/test_lists/waives.txt`, `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19597 - [None][feat] Load quantized Nemotron-H MTP replacements

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19597
- Status/date: merged / 2026-10-02
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py`, `tensorrt_llm/_torch/models/modeling_nemotron_h.py`, `tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py`, `tests/unittest/_torch/modeling/test_modeling_nemotron_h_moe_quant.py`, `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py`; associated commits `50356f3ee3d3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 18 files, +1124/-172, 1778 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +15/-7 (22 lines); hunks: -1,10 +1,12; -15,6 +17,17; symbols: NemotronHHfWeightMapper, map_mtp_module_name, preprocess_weights, _split_mamba2_mixer_in_proj, touching `NemotronHHfWeightMapper, map_mtp_module_name, preprocess_weights`; `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +7/-15 (22 lines); hunks: -14,7 +14,6; -86,13 +85,9 @@ def _get_layer_moe_param(config, layer_idx: int, param_name:...; symbols: _get_layer_moe_param, _remap_hf_quant_module_name, MLPLayer, _moe, touching `_get_layer_moe_param, _remap_hf_quant_module_name, MLPLayer`; `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py` modified +15/-0 (15 lines); hunks: -233,6 +233,21 @@ def _spec_forward_stub():; symbols: _spec_forward_stub, test_nemotron_nano_delegates_draft_loading, test_nemotron_nano_forward_threads_spec_decoding_args, touching `_spec_forward_stub, test_nemotron_nano_delegates_draft_loading, test_nemotron_nano_forward_threads_spec_decoding_args`; `tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py` modified +14/-0 (14 lines); hunks: -26,6 +26,7; -2929,6 +2930,19 @@ def language_model(self) -> torch.nn.Module:; symbols: language_model, draft_config, draft_model, load_draft_weights, touching `language_model, draft_config, draft_model`.
- Code diff details:
  - `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +15/-7 (22 lines); hunks: -1,10 +1,12; -15,6 +17,17; symbols: NemotronHHfWeightMapper, map_mtp_module_name, preprocess_weights, _split_mamba2_mixer_in_proj
  - `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +7/-15 (22 lines); hunks: -14,7 +14,6; -86,13 +85,9 @@ def _get_layer_moe_param(config, layer_idx: int, param_name:...; symbols: _get_layer_moe_param, _remap_hf_quant_module_name, MLPLayer, _moe
  - `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py` modified +15/-0 (15 lines); hunks: -233,6 +233,21 @@ def _spec_forward_stub():; symbols: _spec_forward_stub, test_nemotron_nano_delegates_draft_loading, test_nemotron_nano_forward_threads_spec_decoding_args
  - `tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py` modified +14/-0 (14 lines); hunks: -26,6 +26,7; -2929,6 +2930,19 @@ def language_model(self) -> torch.nn.Module:; symbols: language_model, draft_config, draft_model, load_draft_weights
  - `tests/unittest/_torch/modeling/test_modeling_nemotron_h_moe_quant.py` modified +158/-2 (160 lines); hunks: -13,6 +13,7; -26,6 +27,8; symbols: _make_nemotron_h_moe_config, fake_create_moe, test_nemotron_h_moe_uses_module_prefix_for_mtp_sublayer_quant_config, test_nemotron_h_mtp_quantized_head_inherits_checkpoint_quant_config
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py
@@ -1,10 +1,12 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
-import tensorrt_llm.logger as logger
@@ -15,6 +17,17 @@
+    @staticmethod
+    def map_mtp_module_name(name: str, num_hidden_layers: int) -> str:
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h.py
@@ -14,7 +14,6 @@
-import re
@@ -86,13 +85,9 @@ def _get_layer_moe_param(config, layer_idx: int, param_name: str):
-    name = re.sub(r"(model\.layers\.)?backbone", "model", name)
-    mtp_root = f"model.layers.{num_hidden_layers}"
-    if name in ("mtp", "mtp*", "mtp.*"):
-        return mtp_root
diff -- tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py
@@ -233,6 +233,21 @@ def _spec_forward_stub():
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +15/-7; `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +7/-15; `tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py` modified +14/-0
  - tests: `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py` modified +15/-0; `tests/unittest/_torch/modeling/test_modeling_nemotron_h_moe_quant.py` modified +158/-2
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/modeling/test_kimi_linear_checkpoint.py`, `tests/unittest/_torch/modeling/test_modeling_nemotron_h_moe_quant.py`, `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py`, `tests/unittest/_torch/modeling/test_modeling_speculative.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19702 - [TRTLLM-15824][feat] Enable EVS handoff for Nemotron-H in EPD

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/19702
- Status/date: merged / 2026-10-02
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py`, `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py`, `tests/unittest/_torch/modeling/test_nemotron_h_multimodal_preprocessing.py`; associated commits `6096aa814d4a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +335/-50, 545 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_nemotron_h_multimodal_preprocessing.py` modified +166/-1 (167 lines); hunks: -19,6 +19,7; -32,7 +33,7; symbols: test_expansion_length_matches_get_num_tokens_per_video, TestNemotronEpdEvs, _processor, test_handoff_rebuilds_pruned_video_layout, touching `test_expansion_length_matches_get_num_tokens_per_video, TestNemotronEpdEvs, _processor`; `tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py` modified +63/-21 (84 lines); hunks: -1125,7 +1125,20 @@ def _encoder_fn(multimodal_params, modality):; -2519,13 +2532,55 @@ def build_disagg_prefill_multimodal_inputs(; symbols: _encoder_fn, build_disagg_prefill_multimodal_inputs, forward, touching `_encoder_fn, build_disagg_prefill_multimodal_inputs, forward`; `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py` modified +1/-24 (25 lines); hunks: -128,6 +128,7 @@ def test_nemotron_nano_epd_handoff_preserves_non_contiguous_...; -198,30 +199,6 @@ def test_nemotron_nano_multimodal_encoder_load_by_worker_ro...; symbols: test_nemotron_nano_epd_handoff_preserves_non_contiguous_video_runs, test_nemotron_nano_multimodal_encoder_load_by_worker_role, test_nemotron_nano_rejects_evs_attached_video_embeddings, _spec_forward_stub, touching `test_nemotron_nano_epd_handoff_preserves_non_contiguous_video_runs, test_nemotron_nano_multimodal_encoder_load_by_worker_role, test_nemotron_nano_rejects_evs_attached_video_embeddings`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_nemotron_h_multimodal_preprocessing.py` modified +166/-1 (167 lines); hunks: -19,6 +19,7; -32,7 +33,7; symbols: test_expansion_length_matches_get_num_tokens_per_video, TestNemotronEpdEvs, _processor, test_handoff_rebuilds_pruned_video_layout
  - `tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py` modified +63/-21 (84 lines); hunks: -1125,7 +1125,20 @@ def _encoder_fn(multimodal_params, modality):; -2519,13 +2532,55 @@ def build_disagg_prefill_multimodal_inputs(; symbols: _encoder_fn, build_disagg_prefill_multimodal_inputs, forward
  - `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py` modified +1/-24 (25 lines); hunks: -128,6 +128,7 @@ def test_nemotron_nano_epd_handoff_preserves_non_contiguous_...; -198,30 +199,6 @@ def test_nemotron_nano_multimodal_encoder_load_by_worker_ro...; symbols: test_nemotron_nano_epd_handoff_preserves_non_contiguous_video_runs, test_nemotron_nano_multimodal_encoder_load_by_worker_role, test_nemotron_nano_rejects_evs_attached_video_embeddings, _spec_forward_stub
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_nemotron_h_multimodal_preprocessing.py
@@ -19,6 +19,7 @@
+    NemotronHMultimodalEncoder,
@@ -32,7 +33,7 @@
-from tensorrt_llm.inputs.multimodal_data import AudioData
+from tensorrt_llm.inputs.multimodal_data import AudioData, VideoData
@@ -2472,3 +2473,167 @@ def test_expansion_length_matches_get_num_tokens_per_video(self):
+class TestNemotronEpdEvs:
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py
@@ -1125,7 +1125,20 @@ def _encoder_fn(multimodal_params, modality):
-            embeds, _ = super(NemotronHMultimodalEncoder, self).forward(views)
+            embeds, retained_counts = super(NemotronHMultimodalEncoder, self).forward(views)
+            if retained_counts is not None:
+                for param, counts in zip(multimodal_params, retained_counts, strict=True):
+                    if counts is None:
+                        continue
diff -- tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py
@@ -128,6 +128,7 @@ def test_nemotron_nano_epd_handoff_preserves_non_contiguous_video_runs(
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_nemotron_h_multimodal_preprocessing.py` modified +166/-1; `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py` modified +1/-24
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_h_multimodal.py` modified +63/-21
- Risk and verification: The diff ships test coverage in `tests/unittest/_torch/executor/engine/test_runners.py`, `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py`, `tests/unittest/_torch/modeling/test_nemotron_h_multimodal_preprocessing.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20046 - [None][test] Migrate Nemotron and Mamba validation to KV cache V2

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20046
- Status/date: merged / 2026-10-14
- Trace source: `git log --name-only -- <model-files>` found it through `tests/scripts/perf-sanity/disaggregated/h200_nemotron-super-fp8_8k1k_con64_ctx1_tp2_gen1_tp2_eplb0_mtp0_ccb-NIXL.yaml`; associated commits `681cff123b96`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +17/-37, 137 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/scripts/perf-sanity/disaggregated/h200_nemotron-super-fp8_8k1k_con64_ctx1_tp2_gen1_tp2_eplb0_mtp0_ccb-NIXL.yaml` renamed +9/-6 (15 lines); hunks: -1,3 +1,6; -59,13 +62,13 @@ worker_config:.
- Code diff details:
  - `tests/scripts/perf-sanity/disaggregated/h200_nemotron-super-fp8_8k1k_con64_ctx1_tp2_gen1_tp2_eplb0_mtp0_ccb-NIXL.yaml` renamed +9/-6 (15 lines); hunks: -1,3 +1,6; -59,13 +62,13 @@ worker_config:
- Key code excerpts:

```diff
diff -- tests/scripts/perf-sanity/disaggregated/h200_nemotron-super-fp8_8k1k_con64_ctx1_tp2_gen1_tp2_eplb0_mtp0_ccb-NIXL.yaml
@@ -1,3 +1,6 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
@@ -59,13 +62,13 @@ worker_config:
-      use_kv_cache_manager_v2: false
+      use_kv_cache_manager_v2: true
-      backend: UCX
```

- Extracted files (not manually reviewed):
  - tests: `tests/scripts/perf-sanity/disaggregated/h200_nemotron-super-fp8_8k1k_con64_ctx1_tp2_gen1_tp2_eplb0_mtp0_ccb-NIXL.yaml` renamed +9/-6
- Risk and verification: The selected diff files include tests in `tests/scripts/perf-sanity/disaggregated/h200_nemotron-super-fp8_8k1k_con64_ctx1_tp2_gen1_tp2_eplb0_mtp0_ccb-NIXL.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20525 - [None][docs] Explain Nemotron's use of the Qwen3-Coder tool parser

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20525
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `docs/source/deployment-guide/deployment-guide-for-nemotron-3-on-trtllm.md`; associated commits `75e296f64c90`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +64/-2, 92 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/source/deployment-guide/deployment-guide-for-nemotron-3-on-trtllm.md` modified +2/-0 (2 lines); hunks: -157,6 +157,8 @@ trtllm-serve nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4...; `tensorrt_llm/serve/tool_parser/qwen3_coder_parser.py` modified +22/-2 (24 lines); hunks: -1,3 +1,18; -17,9 +32,14; symbols: Qwen3CoderToolParser, touching `Qwen3CoderToolParser`.
- Code diff details:
  - `docs/source/deployment-guide/deployment-guide-for-nemotron-3-on-trtllm.md` modified +2/-0 (2 lines); hunks: -157,6 +157,8 @@ trtllm-serve nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4...
  - `tensorrt_llm/serve/tool_parser/qwen3_coder_parser.py` modified +22/-2 (24 lines); hunks: -1,3 +1,18; -17,9 +32,14; symbols: Qwen3CoderToolParser
- Key code excerpts:

```diff
diff -- docs/source/deployment-guide/deployment-guide-for-nemotron-3-on-trtllm.md
@@ -157,6 +157,8 @@ trtllm-serve nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 --host 0.0.0.0 --por
+The `qwen3_coder` tool parser handles the function/parameter format shared by Qwen3-Coder, Nemotron 3 Super, and Nemotron 3 Ultra. See {ref}`tool-parser-selection` for the format
diff -- tensorrt_llm/serve/tool_parser/qwen3_coder_parser.py
@@ -1,3 +1,18 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
```

- Extracted files (not manually reviewed):
  - docs: `docs/source/deployment-guide/deployment-guide-for-nemotron-3-on-trtllm.md` modified +2/-0
  - runtime: `tensorrt_llm/serve/tool_parser/qwen3_coder_parser.py` modified +22/-2
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/serve/tool_parser/qwen3_coder_parser.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #20422 - [https://nvbugs/6932723][feat] Support required tool choice for Nemotron Super 3.5 VL

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20422
- Status/date: merged / 2026-10-23
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/serve/extensions/nemotron.py`, `tests/unittest/llmapi/apps/data/nemotron_super_vl_chat_template.jinja`; associated commits `e9093e83771e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 18 files, +1820/-141, 2426 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/llmapi/apps/data/nemotron_super_vl_chat_template.jinja` added +251/-0 (251 lines); hunks: -0,0 +1,251; `tensorrt_llm/serve/extensions/nemotron.py` added +29/-0 (29 lines); hunks: -0,0 +1,29; symbols: NemotronServingExtension, required_tool_choice_mode, touching `NemotronServingExtension, required_tool_choice_mode`.
- Code diff details:
  - `tests/unittest/llmapi/apps/data/nemotron_super_vl_chat_template.jinja` added +251/-0 (251 lines); hunks: -0,0 +1,251
  - `tensorrt_llm/serve/extensions/nemotron.py` added +29/-0 (29 lines); hunks: -0,0 +1,29; symbols: NemotronServingExtension, required_tool_choice_mode
- Key code excerpts:

```diff
diff -- tests/unittest/llmapi/apps/data/nemotron_super_vl_chat_template.jinja
@@ -0,0 +1,251 @@
+{# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+SPDX-License-Identifier: Apache-2.0
+Tool-call layout fixture from NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16,
+chat_template.jinja revision 29dc69d.
+#}
+{% macro render_extra_keys(json_dict, handled_keys) %}
diff -- tensorrt_llm/serve/extensions/nemotron.py
@@ -0,0 +1,29 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/llmapi/apps/data/nemotron_super_vl_chat_template.jinja` added +251/-0
  - runtime: `tensorrt_llm/serve/extensions/nemotron.py` added +29/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/llmapi/apps/data/nemotron_super_vl_chat_template.jinja`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20330 - [https://nvbugs/6758946][fix] Compare teacher-forced logits in the Nemotron VL image batch-equivalence test

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20330
- Status/date: merged / 2026-10-29
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py`; associated commits `e0892ee7561f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +43/-97, 178 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py` modified +43/-96 (139 lines); hunks: -502,82 +502,6 @@ def test_nemotron_nano_v2_vl_model_sanity_check(; -604,36 +528,27 @@ def __call__(; symbols: test_nemotron_nano_v2_vl_model_sanity_check, test_nemotron_nano_v2_vl_image_batch_equivalence, _build_inputs, _ForceTokenScript, touching `test_nemotron_nano_v2_vl_model_sanity_check, test_nemotron_nano_v2_vl_image_batch_equivalence, _build_inputs`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py` modified +43/-96 (139 lines); hunks: -502,82 +502,6 @@ def test_nemotron_nano_v2_vl_model_sanity_check(; -604,36 +528,27 @@ def __call__(; symbols: test_nemotron_nano_v2_vl_model_sanity_check, test_nemotron_nano_v2_vl_image_batch_equivalence, _build_inputs, _ForceTokenScript
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py
@@ -502,82 +502,6 @@ def test_nemotron_nano_v2_vl_model_sanity_check(
-@pytest.mark.threadleak(enabled=False)
-def test_nemotron_nano_v2_vl_image_batch_equivalence(nano_llm_model):
-    """End-to-end equivalence check for cross-request image batching.
-    Two distinct image+prompt requests are sent (a) together in one
-    `generate` call so the engine batches them in a single forward step
-    (and thus a single `_encode_image_group` invocation with two
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py` modified +43/-96
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_nemotron_h_multimodal.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20285 - [https://nvbugs/6787519][fix] Initialize Nemotron-H-Puzzle configuration correctly

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20285
- Status/date: merged / 2026-11-02
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_nemotron_h.py`, `tests/unittest/_torch/modeling/test_nemotron_h_puzzle_config.py`; associated commits `b1b7ff1de5a7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +105/-1, 114 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +1/-1 (2 lines); hunks: -53,7 +53,7; symbols: NemotronHPuzzleConfig, touching `NemotronHPuzzleConfig`; `tests/unittest/_torch/modeling/test_nemotron_h_puzzle_config.py` added +104/-0 (104 lines); hunks: -0,0 +1,104; symbols: puzzle_fields, _assert_layer_fields, test_autoconfig_derives_puzzle_layer_fields, test_puzzle_config_round_trip, touching `puzzle_fields, _assert_layer_fields, test_autoconfig_derives_puzzle_layer_fields`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +1/-1 (2 lines); hunks: -53,7 +53,7; symbols: NemotronHPuzzleConfig
  - `tests/unittest/_torch/modeling/test_nemotron_h_puzzle_config.py` added +104/-0 (104 lines); hunks: -0,0 +1,104; symbols: puzzle_fields, _assert_layer_fields, test_autoconfig_derives_puzzle_layer_fields, test_puzzle_config_round_trip
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_nemotron_h.py
@@ -53,7 +53,7 @@
-class NemotronHPuzzleConfig(PretrainedConfig):
+class NemotronHPuzzleConfig(NemotronHConfig):
diff -- tests/unittest/_torch/modeling/test_nemotron_h_puzzle_config.py
@@ -0,0 +1,104 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_nemotron_h.py` modified +1/-1
  - tests: `tests/unittest/_torch/modeling/test_nemotron_h_puzzle_config.py` added +104/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_nemotron_h_puzzle_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21550 - [https://nvbugs/7013279][fix] Set host_cache_size 0 for the GB300 Nemotron-Ultra-V3 TEP4 MTP6 perf case

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21550
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `tests/scripts/perf-sanity/aggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml`; associated commits `508f8dddefa8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-0, 8 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/scripts/perf-sanity/aggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml` modified +1/-0 (1 lines); hunks: -53,6 +53,7 @@ server_configs:.
- Code diff details:
  - `tests/scripts/perf-sanity/aggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml` modified +1/-0 (1 lines); hunks: -53,6 +53,7 @@ server_configs:
- Key code excerpts:

```diff
diff -- tests/scripts/perf-sanity/aggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml
@@ -53,6 +53,7 @@ server_configs:
+      host_cache_size: 0
```

- Extracted files (not manually reviewed):
  - tests: `tests/scripts/perf-sanity/aggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml` modified +1/-0
- Risk and verification: The selected diff files include tests in `tests/scripts/perf-sanity/aggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22864 - [None][fix] Map the Nemotron-H backbone embedding key to embed_tokens

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22864
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py`, `tests/unittest/_torch/models/checkpoints/hf/test_nemotron_h_weight_mapper.py`; associated commits `b5209bb7d3db`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +63/-3, 74 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/models/checkpoints/hf/test_nemotron_h_weight_mapper.py` added +60/-0 (60 lines); hunks: -0,0 +1,60; symbols: _mapper, test_embedding_key_mapping, touching `_mapper, test_embedding_key_mapping`; `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +3/-3 (6 lines); hunks: -75,9 +75,9 @@ def _split_mamba2_mixer_in_proj(w: torch.Tensor) -> torch.Tensor:; symbols: _split_mamba2_mixer_in_proj, touching `_split_mamba2_mixer_in_proj`.
- Code diff details:
  - `tests/unittest/_torch/models/checkpoints/hf/test_nemotron_h_weight_mapper.py` added +60/-0 (60 lines); hunks: -0,0 +1,60; symbols: _mapper, test_embedding_key_mapping
  - `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +3/-3 (6 lines); hunks: -75,9 +75,9 @@ def _split_mamba2_mixer_in_proj(w: torch.Tensor) -> torch.Tensor:; symbols: _split_mamba2_mixer_in_proj
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/models/checkpoints/hf/test_nemotron_h_weight_mapper.py
@@ -0,0 +1,60 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py
@@ -75,9 +75,9 @@ def _split_mamba2_mixer_in_proj(w: torch.Tensor) -> torch.Tensor:
-            # change embedding layer to embed_token
-            if "embeddings" in key:
-                key = key.replace("embeddings", "embed_tokens")
+            # change embedding layer to embed_token. Shipped checkpoints name it
+            # `embeddings`; transformers 5.x save_pretrained writes `embedding`.
+            key = re.sub(r"(^|\.)embeddings?\.", r"\1embed_tokens.", key)
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/models/checkpoints/hf/test_nemotron_h_weight_mapper.py` added +60/-0
  - runtime: `tensorrt_llm/_torch/models/checkpoints/hf/nemotron_h_weight_mapper.py` modified +3/-3
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/models/checkpoints/hf/test_nemotron_h_weight_mapper.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23302 - [None][test] Clean up QA multi-node perf configs: remove Kimi-K2.5 and unused configs, add Nemotron-Ultra-V3

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23302
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `tests/scripts/perf/disaggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml`; associated commits `c574899bdff7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 23 files, +204/-2400, 2678 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/scripts/perf/disaggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml` added +173/-0 (173 lines); hunks: -0,0 +1,173.
- Code diff details:
  - `tests/scripts/perf/disaggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml` added +173/-0 (173 lines); hunks: -0,0 +1,173
- Key code excerpts:

```diff
diff -- tests/scripts/perf/disaggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml
@@ -0,0 +1,173 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
```

- Extracted files (not manually reviewed):
  - tests: `tests/scripts/perf/disaggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml` added +173/-0
- Risk and verification: The selected diff files include tests in `tests/scripts/perf/disaggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23552 - [None][test] Prune Nemotron CI tests and tier the remaining coverage

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23552
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `tests/scripts/perf-sanity/aggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml`, `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`, `tests/unittest/_torch/modules/tests_lora_modules/test_nemotron_h_lora_sanity.py`; associated commits `4734fd2e3836`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 64 files, +170/-5332, 6423 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` removed +0/-434 (434 lines); hunks: -1,434 +0,0; symbols: get_logprobs, extract_decode_logprobs, create_nemotron_h_llm, test_nemotron_h_sanity, touching `get_logprobs, extract_decode_logprobs, create_nemotron_h_llm`; `tests/scripts/perf/disaggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml` removed +0/-173 (173 lines); hunks: -1,173 +0,0; `tests/scripts/perf-sanity/aggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml` modified +1/-104 (105 lines); hunks: -1,23 +1,4; -28,50 +9,6 @@ metadata:; `tests/unittest/_torch/modules/tests_lora_modules/test_nemotron_h_lora_sanity.py` modified +4/-77 (81 lines); hunks: -12,87 +12,11; -110,6 +34,7 @@ def _make_model_config(n_lora_layers):; symbols: _get_lora_config, TestNemotronHLoRA, setup, _run_generate, touching `_get_lora_config, TestNemotronHLoRA, setup`.
- Code diff details:
  - `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` removed +0/-434 (434 lines); hunks: -1,434 +0,0; symbols: get_logprobs, extract_decode_logprobs, create_nemotron_h_llm, test_nemotron_h_sanity
  - `tests/scripts/perf/disaggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml` removed +0/-173 (173 lines); hunks: -1,173 +0,0
  - `tests/scripts/perf-sanity/aggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml` modified +1/-104 (105 lines); hunks: -1,23 +1,4; -28,50 +9,6 @@ metadata:
  - `tests/unittest/_torch/modules/tests_lora_modules/test_nemotron_h_lora_sanity.py` modified +4/-77 (81 lines); hunks: -12,87 +12,11; -110,6 +34,7 @@ def _make_model_config(n_lora_layers):; symbols: _get_lora_config, TestNemotronHLoRA, setup, _run_generate
- Key code excerpts:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_nemotron_h.py
@@ -1,434 +0,0 @@
-# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-# SPDX-License-Identifier: Apache-2.0
-import pytest
-import torch
-from utils.llm_data import llm_models_root
-from utils.util import (skip_fp8_pre_ada, skip_gpu_memory_less_than,
diff -- tests/scripts/perf/disaggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml
@@ -1,173 +0,0 @@
-# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-# SPDX-License-Identifier: Apache-2.0
-#
-# Licensed under the Apache License, Version 2.0 (the "License");
-# you may not use this file except in compliance with the License.
-# You may obtain a copy of the License at
diff -- tests/scripts/perf-sanity/aggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml
@@ -1,23 +1,4 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` removed +0/-434; `tests/scripts/perf/disaggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml` removed +0/-173; `tests/scripts/perf-sanity/aggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml` modified +1/-104; `tests/unittest/_torch/modules/tests_lora_modules/test_nemotron_h_lora_sanity.py` modified +4/-77
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`, `tests/scripts/perf/disaggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml`, `tests/scripts/perf-sanity/aggregated/gb300_nemotron_ultra_v3_fp4_grace_blackwell.yaml`, `tests/unittest/_torch/modules/tests_lora_modules/test_nemotron_h_lora_sanity.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22978 - [None][feat] Add Nemotron shortcut model support to Modeling V2

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22978
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/configs/nemotron_shortcut.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/attention_metadata.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/bf16__sm_103__default/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/bf16__sm_103__default/modeling.py` and 84 files; associated commits `39e9d4534b69`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 126 files, +12997/-100, 13916 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/attention/qsa_paged_sparse_gqa_nvfp4.py` added +1218/-0 (1218 lines); hunks: -0,0 +1,1218; symbols: _spec, _decode, _tp4_context, _dep4_context, touching `_spec, _decode, _tp4_context`; `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/decoder.py` added +964/-0 (964 lines); hunks: -0,0 +1,964; symbols: rms_norm, _apply_candidate_rows, _quantized_projection, _segmented_projection, touching `rms_norm, _apply_candidate_rows, _quantized_projection`; `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/attention/qsa_paged_kv_store_nvfp4.py` added +592/-0 (592 lines); hunks: -0,0 +1,592; symbols: _spec, _rcp_approx, _e2m1x2, _quantize_row, touching `_spec, _rcp_approx, _e2m1x2`; `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/input_processor.py` added +465/-0 (465 lines); hunks: -0,0 +1,465; symbols: _size, _unit_rgb, ShortcutInputProcessor, __init__, touching `_size, _unit_rgb, ShortcutInputProcessor`.
- Code diff details:
  - `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/attention/qsa_paged_sparse_gqa_nvfp4.py` added +1218/-0 (1218 lines); hunks: -0,0 +1,1218; symbols: _spec, _decode, _tp4_context, _dep4_context
  - `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/decoder.py` added +964/-0 (964 lines); hunks: -0,0 +1,964; symbols: rms_norm, _apply_candidate_rows, _quantized_projection, _segmented_projection
  - `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/attention/qsa_paged_kv_store_nvfp4.py` added +592/-0 (592 lines); hunks: -0,0 +1,592; symbols: _spec, _rcp_approx, _e2m1x2, _quantize_row
  - `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/input_processor.py` added +465/-0 (465 lines); hunks: -0,0 +1,465; symbols: _size, _unit_rgb, ShortcutInputProcessor, __init__
  - `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/indexer.py` added +444/-0 (444 lines); hunks: -0,0 +1,444; symbols: _Layout, __init__, _Pass, _DecodeBuffers
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/attention/qsa_paged_sparse_gqa_nvfp4.py
@@ -0,0 +1,1218 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""QSA sparse GQA over an NVFP4 paged pool: attention over explicitly selected tokens."""
+from __future__ import annotations
+from typing import Optional
+import torch
diff -- tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/decoder.py
@@ -0,0 +1,964 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Packed text decoder with wide residual connections, GDP and shortcut MoE."""
+from __future__ import annotations
+import os
+from collections.abc import Callable, Mapping, Sequence
diff -- tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/attention/qsa_paged_kv_store_nvfp4.py
@@ -0,0 +1,592 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/attention/qsa_paged_sparse_gqa_nvfp4.py` added +1218/-0; `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/decoder.py` added +964/-0; `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/attention/qsa_paged_kv_store_nvfp4.py` added +592/-0; `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/input_processor.py` added +465/-0; `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/indexer.py` added +444/-0; `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/manifest.py` added +383/-0
  - tests: `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/ops/attention/test_modeling_v2_qsa_paged_kv_store_nvfp4.py` added +399/-0; `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_routing.py` added +379/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/ops/attention/test_modeling_v2_qsa_paged_kv_store_nvfp4.py`, `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_routing.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23730 - [None][feat] Add online EPLB for Nemotron Shortcut

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23730
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/decoder.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/expert_placement.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/mtp.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/multimodal.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/mxfp8__sm_10x__default/weights.py` and 14 files; associated commits `c194b27fee81`
- Generated inventory (not a manual audit): GitHub files API, 20 files, +1390/-160, 2009 patch lines available.

- `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_online_eplb.py` added +635/-0 (635 lines); hunks: -0,0 +1,635; symbols: _RecordingSharer, __init__, share_host_tensor_with_shape, pre_register_host_tensor_with_shape
- `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_routing.py` modified +164/-17 (181 lines); hunks: -19,6 +19,7; -56,6 +57,8 @@ def _route(; symbols: _route, test_rejects_unsupported_cache_layout, test_rejects_online_expert_placement, test_admits_expert_placement
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/mxfp8__sm_10x__default/weights.py` modified +122/-25 (147 lines); hunks: -5,10 +5,12; -51,6 +53,50 @@ def plan_weights(model_config: Any) -> tuple[dict, dict, dict]:; symbols: plan_weights, _read_mxfp8_weight, _read_mxfp8_scale, _load_projection
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/nvfp4__sm_10x__default/weights.py` modified +128/-9 (137 lines); hunks: -6,10 +6,12; -52,9 +54,8 @@ def declare(; symbols: declare, check_shape, view
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/decoder.py` modified +87/-49 (136 lines); hunks: -20,7 +20,7; -250,14 +250,20 @@ def __init__(self, model_config: Any) -> None:; symbols: __init__, _declare_moe, slot_weights, bind_eplb_slots
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/expert_placement.py` modified +71/-16 (87 lines); hunks: -1,14 +1,19; -17,29 +22,51 @@ def placement_slots(; symbols: _mtp_enabled, placement_slots, create_placements
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/routing.py` modified +54/-7 (61 lines); hunks: -11,6 +11,7; -41,6 +42,20; symbols: route
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/multimodal.py` modified +27/-24 (51 lines); hunks: -107,29 +107,32 @@ def forward(; symbols: forward

```diff
diff -- tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_online_eplb.py
@@ -0,0 +1,635 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Core unit tests for Nemotron Shortcut online EPLB host sharing, binding, scope, and migration."""
+from __future__ import annotations
+import os
+from dataclasses import replace
diff -- tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_routing.py
@@ -19,6 +19,7 @@
+    LoadFormat,
@@ -56,6 +57,8 @@ def _route(
+    load_format=None,
+    checkpoint_format=None,
@@ -124,6 +127,13 @@ def _route(
+    if load_format is not None or checkpoint_format is not None:
diff -- tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/mxfp8__sm_10x__default/weights.py
@@ -5,10 +5,12 @@
```

### PR #23910 - [None][test] Add coverage for NemotronHForCausalLM

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23910
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py`; associated commits `5e91a616f461`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +108/-0, 131 patch lines available.

- `tests/unittest/_torch/modeling/test_modeling_nemotron_h.py` modified +107/-0 (107 lines); hunks: -5,15 +5,122; symbols: test_nemotron_h_forward_reference, rms_norm

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_nemotron_h.py
@@ -5,15 +5,122 @@
+import torch.nn.functional as F
+from transformers import PretrainedConfig
+from tensorrt_llm._torch.attention.backends import TrtllmAttentionMetadata
+from tensorrt_llm._torch.model_config import ModelConfig
+from tensorrt_llm._torch.models.modeling_nemotron_h import NemotronHForCausalLM
+from tensorrt_llm._torch.models.modeling_utils import get_registered_model_class
```

### PR #23482 - [None][feat] Support 8-GPU BF16 Nemotron Shortcut TP8/DP8 on 2x4 SM100/SM103 and 1x8 SM103

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23482
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/decoder.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/routing.py`, `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_decoder_math.py`, `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_routing.py`; associated commits `0baeae992c52`
- Generated inventory (not a manual audit): GitHub files API, 5 files, +319/-25, 524 patch lines available.

- `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_decoder_math.py` modified +94/-15 (109 lines); hunks: -34,35 +34,47 @@ def test_branch_norm_rounds_before_applying_weight():; -75,26 +87,27 @@ def run(strategy, *, attn_dp=False, det=False):; symbols: test_branch_norm_rounds_before_applying_weight, test_decoder_allreduce_strategy_selection, run, build
- `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_routing.py` modified +107/-0 (107 lines); hunks: -34,6 +34,12; -56,6 +62,9 @@ def _route(; symbols: _clean_env, _route
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/routing.py` modified +57/-8 (65 lines); hunks: -26,7 +26,7; -35,6 +35,7; symbols: route
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/decoder.py` modified +60/-1 (61 lines); hunks: -144,6 +144,39 @@ def bind_projection(weight: Any) -> Callable[..., torch.Ten...; -177,6 +210,7 @@ def __init__(self, model_config: Any) -> None:; symbols: bind_projection, _verify_single_node_tp8_mpi, ShortcutDecoder, __init__

```diff
diff -- tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_decoder_math.py
@@ -34,35 +34,47 @@ def test_branch_norm_rounds_before_applying_weight():
+    from mpi4py import MPI
+    import tensorrt_llm._utils as utils
+    import tensorrt_llm.bindings as bindings
+    import tensorrt_llm.bindings.BuildInfo as build_info
+    from tensorrt_llm._torch.distributed import ops as dist_ops
+    AR = AllReduceStrategy
diff -- tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_routing.py
@@ -34,6 +34,12 @@
+@pytest.fixture(autouse=True)
+def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
+    for var in ("TLLM_DISABLE_MPI", "RAY_LOCAL_WORLD_SIZE", "FORCE_DETERMINISTIC"):
+        monkeypatch.delenv(var, raising=False)
@@ -56,6 +62,9 @@ def _route(
+    gpus_per_node: int = 8,
diff -- tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/routing.py
@@ -26,7 +26,7 @@
```

### PR #23738 - [None][feat] Serve Nemotron Shortcut on Rubin (SM107)

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23738
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/archs.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/bf16__sm_10x__default/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/bf16__sm_10x__default/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/bf16__sm_10x__default/multimodal.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/bf16__sm_10x__default/weights.py` and 37 files; associated commits `90213aa95cb8`
- Generated inventory (not a manual audit): GitHub files API, 42 files, +907/-160, 1828 patch lines available.

- `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_decoder_math.py` modified +252/-47 (299 lines); hunks: -1,15 +1,22; -32,14 +39,254 @@ def test_branch_norm_rounds_before_applying_weight():; symbols: test_logit_correction_only_affects_expert_selection, test_branch_norm_rounds_before_applying_weight, _text_config, test_graph_decode_comparator_guards_near_tie_flips
- `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_routing.py` modified +176/-11 (187 lines); hunks: -10,6 +10,8; -34,6 +36,11; symbols: _full_hbm, _clean_env, _route, test_qualified_mapping_uses_default
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/decoder.py` modified +110/-4 (114 lines); hunks: -8,11 +8,14; -22,7 +25,10; symbols: __init__, _fixed_rows, moe, _blend_streams_matmul
- `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_mtp_verify.py` modified +84/-1 (85 lines); hunks: -9,6 +9,7; -150,7 +151,10 @@ def mix(inputs, layer_cache, step_slots):; symbols: mix, test_verify_sparse_queries_see_only_their_own_causal_prefix, get_index_k_buffer, test_mtp_draft_layer_norms_ignore_cobatched_rows
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/routing.py` modified +37/-10 (47 lines); hunks: -23,6 +23,7; -59,14 +60,24; symbols: _device_memory_gib, _fits_full_layouts, route
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/archs.py` added +37/-0 (37 lines); hunks: -0,0 +1,37; symbols: served, served_names
- `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_native_experts.py` modified +7/-6 (13 lines); hunks: -7,6 +7,7; -73,8 +74,8 @@ def test_unquantized_mtp_experts_use_per_expert_tp_windows():; symbols: test_unquantized_mtp_experts_use_per_expert_tp_windows, test_expert_calibration_and_weighted_fc2_across_ep, oracle, test_separate_attention_scales_and_padded_segmented_projection
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/mtp.py` modified +5/-6 (11 lines); hunks: -11,7 +11,6; -72,8 +71,8 @@ def forward(; symbols: DraftLayer, forward, DraftModel

```diff
diff -- tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_decoder_math.py
@@ -1,15 +1,22 @@
+from __future__ import annotations
+from typing import TYPE_CHECKING
+from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import archs
+if TYPE_CHECKING:
+    from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig
@@ -32,14 +39,254 @@ def test_branch_norm_rounds_before_applying_weight():
diff -- tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_routing.py
@@ -10,6 +10,8 @@
+from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import archs
+from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import routing as routing_module
@@ -34,6 +36,11 @@
+@pytest.fixture(autouse=True)
+def _full_hbm(monkeypatch: pytest.MonkeyPatch) -> None:
+    monkeypatch.setattr(routing_module, "_device_memory_gib", lambda: 279.8)
diff -- tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/decoder.py
@@ -8,11 +8,14 @@
```

### PR #24193 - [None][refactor] Migrate Nemotron Shortcut VLM to V2 composite

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/24193
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/bf16__sm_10x__default/multimodal.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/decoder.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/multimodal.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/mxfp8__sm_10x__default/multimodal.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/nvfp4__sm_10x__default/multimodal.py` and 9 files; associated commits `2af88e8b43fb`
- Generated inventory (not a manual audit): GitHub files API, 9 files, +431/-205, 845 patch lines available.

- `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_multimodal_frontend.py` modified +253/-51 (304 lines); hunks: -10,13 +10,21; -171,8 +179,12 @@ def test_chat_placeholder_and_disabled_encoder(; symbols: test_chat_placeholder_and_disabled_encoder, _Base, __init__, load_weights
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/multimodal.py` modified +54/-112 (166 lines); hunks: -1,138 +1,80; symbols: _TokenEmbeddings, __init__, num_embeddings, __call__
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/vision.py` modified +51/-15 (66 lines); hunks: -5,6 +5,7; -148,9 +149,23 @@ def _manifest(vision: "ShortcutVisionFrontend") -> dict:; symbols: _manifest, ShortcutVisionFrontend, __init__, parameter
- `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_routing.py` modified +31/-2 (33 lines); hunks: -9,7 +9,7; -25,6 +25,7; symbols: test_allreduce_strategy_and_disabled_mm_encoder, test_routed_v2_target_declares_multimodal_feature_gates
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/decoder.py` modified +24/-1 (25 lines); hunks: -16,6 +16,7; -185,6 +186,23 @@ def _verify_single_node_tp8_mpi(world_size: int) -> bool:; symbols: _verify_single_node_tp8_mpi, _TokenEmbeddings, __init__, weight
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/routing.py` modified +6/-6 (12 lines); hunks: -359,9 +359,9 @@ def route(model_config: Any, llm_args: Any, compute_capabili...; -378,9 +378,9 @@ def route(model_config: Any, llm_args: Any, compute_capabili...; symbols: route
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/bf16__sm_10x__default/multimodal.py` modified +4/-6 (10 lines); hunks: -1,13 +1,11; symbols: ShortcutBf16ForConditionalGeneration, ShortcutBf16ForConditionalGenerationV2
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/mxfp8__sm_10x__default/multimodal.py` modified +4/-6 (10 lines); hunks: -1,13 +1,11; symbols: ShortcutMxfp8ForConditionalGeneration, ShortcutMxfp8ForConditionalGenerationV2

```diff
diff -- tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_multimodal_frontend.py
@@ -10,13 +10,21 @@
-from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutConfig
+from tensorrt_llm._torch.configs.nemotron_shortcut import (
+    NemotronShortcutConfig,
+    NemotronShortcutTextConfig,
+)
-from tensorrt_llm.inputs.multimodal import MULTIMODAL_ENCODER_ITEM_METADATA_KEY
diff -- tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/multimodal.py
@@ -1,138 +1,80 @@
-"""Fuse projected visual rows into the shared text decoder."""
+"""Compose the Shortcut text decoder with its Pixtral vision tower."""
-from collections.abc import Mapping, Sequence
-from typing import Any
+from dataclasses import replace
+from typing import TYPE_CHECKING, Any
diff -- tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/vision.py
@@ -5,6 +5,7 @@
```

### PR #23857 - [None][perf] Fuse Nemotron Shortcut NVFP4 MoE with CuTe DSL

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23857
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/decoder.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/nvfp4__sm_10x__default/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/nvfp4__sm_10x__default/ops.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/nvfp4__sm_10x__default/weights.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/moe/__init__.py` and 8 files; associated commits `04d4cf4b1ec4`
- Generated inventory (not a manual audit): GitHub files API, 11 files, +1683/-67, 2272 patch lines available.

- `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/ops/moe/test_nvfp4_fused_moe.py` added +914/-0 (914 lines); hunks: -0,0 +1,914; symbols: _case, weights, _unit_case, _grouped
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/moe/nvfp4_fused_moe.py` added +361/-0 (361 lines); hunks: -0,0 +1,361; symbols: _ones_scales, _dequantize_linear_nvfp4, Nvfp4FusedMoe, __call__
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/nvfp4__sm_10x__default/modeling.py` modified +42/-1 (43 lines); hunks: -5,17 +5,23; -62,6 +68,41 @@ def _attention_views(self, prefix: str) -> dict[str, Any]:; symbols: Nvfp4Decoder, __init__, _attention_views, _moe_views
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/nvfp4__sm_10x__default/ops.py` modified +36/-1 (37 lines); hunks: -14,8 +14,9; -57,3 +58,37 @@ def apply_experts(; symbols: apply_experts, fused_nvfp4_experts
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/nvfp4__sm_10x__default/weights.py` modified +25/-0 (25 lines); hunks: -336,6 +336,24 @@ def _read_host_expert_plane(; -353,6 +371,13 @@ def _share_experts(core: Any, weights: Mapping[str, Any]) -...; symbols: _read_host_expert_plane, _all_logical_input_scales_uniform, _share_experts, _kv_scale_keys
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/moe/__init__.py` added +2/-0 (2 lines); hunks: -0,0 +1,2
- `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_online_eplb.py` modified +2/-0 (2 lines); hunks: -555,8 +555,10 @@ def test_nvfp4_real_online_balancer_migrates_weights_and_de...; symbols: test_nvfp4_real_online_balancer_migrates_weights_and_derived_scales
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/decoder.py` modified +1/-0 (1 lines); hunks: -323,6 +323,7 @@ def __init__(self, model_config: Any) -> None:; symbols: __init__

```diff
diff -- tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/ops/moe/test_nvfp4_fused_moe.py
@@ -0,0 +1,914 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Numerical and routing coverage for the fused NVFP4 expert path."""
+from functools import partial
+from types import SimpleNamespace
+import pytest
diff -- tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/moe/nvfp4_fused_moe.py
@@ -0,0 +1,361 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""NVFP4 routed experts with clamped, pre-FC2 weighted activations."""
+import torch
+from torch.nn import functional as F
+from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
diff -- tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/nvfp4__sm_10x__default/modeling.py
@@ -5,17 +5,23 @@
```

### PR #23484 - [None][feat] Add SM90 Hopper support for Nemotron Shortcut in Modeling V2

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23484
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/archs.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/bf16__sm_90__default/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/bf16__sm_90__default/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/bf16__sm_90__default/multimodal.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/bf16__sm_90__default/weights.py` and 65 files; associated commits `c4ac00050de8`
- Generated inventory (not a manual audit): GitHub files API, 76 files, +7006/-450, 9348 patch lines available.

- `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_decoder_math.py` modified +973/-8 (981 lines); hunks: -305,21 +305,25 @@ def test_decoder_allreduce_strategy_selection(monkeypatch):; -365,6 +369,8 @@ def run(*args, **kwargs):; symbols: test_decoder_allreduce_strategy_selection, build, run, _loc
- `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_routing.py` modified +733/-13 (746 lines); hunks: -11,7 +11,6; -37,14 +36,22; symbols: _full_hbm, _clean_env, _route
- `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_sm90_quantized_weights.py` added +688/-0 (688 lines); hunks: -0,0 +1,688; symbols: _patch_cpu_init, _fake_register, _tiny_cfg, _tiny_mapping
- `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/ops/gemm/test_projection_ops.py` modified +352/-2 (354 lines); hunks: -12,21 +12,44; -67,6 +90,7 @@ def _assert_active(actual: torch.Tensor, expected: torch.Tenso...; symbols: _assert_active, test_fp8_projection_cells, test_fp8_projection_sm90_cells, _fixed_fp8
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/gemm/mxfp8_w8a16.py` added +343/-0 (343 lines); hunks: -0,0 +1,343; symbols: _ue8m0_to_f32, _dequant_mxfp8_2d_kernel, _dequant_mxfp8_active_kernel, dequant_mxfp8_2d_triton
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/nvfp4__sm_90__default/weights.py` added +332/-0 (332 lines); hunks: -0,0 +1,332; symbols: Projection, is_bank, suffixes, declare
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/gemm/nvfp4_w4a16.py` added +327/-0 (327 lines); hunks: -0,0 +1,327; symbols: _dequant_linear_reference, Nvfp4W4A16Projection, __call__, reference
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/decoder.py` modified +209/-42 (251 lines); hunks: -18,6 +18,7; -38,6 +39,15; symbols: ShortcutDecoder, __init__

```diff
diff -- tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_decoder_math.py
@@ -305,21 +305,25 @@ def test_decoder_allreduce_strategy_selection(monkeypatch):
-    def build(strategy, *, attn_dp=False, det=False, world=4, gpn=8):
+    def build(strategy, *, attn_dp=False, det=False, world=4, tp=None, pp=1, rank=0, gpn=8):
+        tp_size = world if tp is None else tp
-            num_attention_heads=world,
-            gdp_num_heads=world,
-            gdp_num_groups=world,
diff -- tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_routing.py
@@ -11,7 +11,6 @@
-from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import routing as routing_module
@@ -37,14 +36,22 @@
+_REAL_DEVICE_MEMORY_GIB = archs.device_memory_gib
-    monkeypatch.setattr(routing_module, "_device_memory_gib", lambda: 279.8)
+    monkeypatch.setattr(archs, "device_memory_gib", lambda: 279.8)
-    for var in ("TLLM_DISABLE_MPI", "RAY_LOCAL_WORLD_SIZE", "FORCE_DETERMINISTIC"):
diff -- tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_sm90_quantized_weights.py
@@ -0,0 +1,688 @@
```

### PR #24010 - [None][perf] Add fused dense ops and low-M NVFP4/FP8 GEMM kernels for Nemotron Shortcut

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/24010
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/dense/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/dense/act_quant.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/dense/aten_reduce.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/dense/clamped_relu2.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/dense/ptx_math.py` and 30 files; associated commits `c4968ef191e1`
- Generated inventory (not a manual audit): GitHub files API, 30 files, +6996/-0, 7026 patch lines available.

- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/gemm/nvfp4_low_m.py` added +1744/-0 (1744 lines); hunks: -0,0 +1,1744; symbols: _quantize_block, _rcp_approx_ftz, _ld_global_v4, _ld_global_f32
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/dense/wide_residual.py` added +768/-0 (768 lines); hunks: -0,0 +1,768; symbols: row_split, mix_groups, WideResidualKernel, __init__
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/gemm/fp8_merged.py` added +749/-0 (749 lines); hunks: -0,0 +1,749; symbols: _seg_rescale_split_kernel, _validate_scales_and_weight, _cublas_rescale_split, _kernel_class
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/dense/rms_norm.py` added +488/-0 (488 lines); hunks: -0,0 +1,488; symbols: aten_block_sum, accumulate_squares, normalize_into, store_normalized
- `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/ops/gemm/test_modeling_v2_low_m_gemm.py` added +427/-0 (427 lines); hunks: -0,0 +1,427; symbols: _make_nvfp4_weight, test_fp8_merged_gemm_certified_cells, test_nvfp4_low_m_gemm_certified_cells, test_nvfp4_preq_low_m_gemm_certified_cells
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/dense/clamped_relu2.py` added +323/-0 (323 lines); hunks: -0,0 +1,323; symbols: ClampedRelu2Kernel, __init__, __call__, _activate
- `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/ops/residual/test_modeling_v2_wide_residual_reads.py` added +284/-0 (284 lines); hunks: -0,0 +1,284; symbols: _build_wide, test_wide_residual_reads_certified_cells, test_wide_residual_reads_fp8_certified_cells, test_wide_residual_reads_nvfp4_certified_cells
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/dense/act_quant.py` added +277/-0 (277 lines); hunks: -0,0 +1,277; symbols: _asm, _f32, rcp_rn, rcp_approx_ftz

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/gemm/nvfp4_low_m.py
@@ -0,0 +1,1744 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""NVFP4 projection at decode row counts with the activation quantization inside the kernel.
+``y[m, n] = bf16(alpha * sum_k Q(x)[m, k] * W[n, k])`` for ``m < M <= tile_n`` BF16 rows
+``x`` and an NVFP4 weight ``W`` (packed E2M1, one E4M3 scale per 16 values of K in the 128x4
+swizzled layout). ``Q`` is ``fp4_quantize``'s arithmetic with the projection's global activation
diff -- tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/dense/wide_residual.py
@@ -0,0 +1,768 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Wide residual stream update, reads and their RMSNorms in one launch.
+The decoder keeps ``S`` FP32 residual streams per token. A block first applies the pending
+write (``streams * retain + update * write``, one FMA after the rounded retain, as
+``torch.addcmul``), then mixes the streams with each read's factors, rounds the mix to BF16
diff -- tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/gemm/fp8_merged.py
@@ -0,0 +1,749 @@
```

### PR #24011 - [None][perf] Add low-M NVFP4 MoE engine and fused router ops for Nemotron Shortcut

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/24011
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/moe/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/moe/router.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/moe/routing_tail.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/moe/small_m_experts.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/moe/fused_router.py` and 10 files; associated commits `7a010819ac36`
- Generated inventory (not a manual audit): GitHub files API, 11 files, +3067/-0, 3078 patch lines available.

- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/moe/small_m_experts.py` added +1486/-0 (1486 lines); hunks: -0,0 +1,1486; symbols: _round_bf16, _bf16_bits, _st_global_zero_v4, _red_add_f32
- `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/ops/moe/test_modeling_v2_small_m_nvfp4_moe.py` added +444/-0 (444 lines); hunks: -0,0 +1,444; symbols: _quantize_experts, _make_problem, _misalign_u8, test_small_m_nvfp4_moe_cells
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/moe/small_m_nvfp4_moe.py` added +272/-0 (272 lines); hunks: -0,0 +1,272; symbols: SmallMNvfp4Moe, __call__, reference, is_valid
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/moe/router.py` added +247/-0 (247 lines); hunks: -0,0 +1,247; symbols: _router_partials, _select_experts, _splits, router_partials
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/moe/small_m_nvfp4_preq_moe.py` added +243/-0 (243 lines); hunks: -0,0 +1,243; symbols: _dequantize_linear_nvfp4, SmallMNvfp4PreQMoe, __call__, reference
- `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/ops/moe/test_modeling_v2_fused_router.py` added +135/-0 (135 lines); hunks: -0,0 +1,135; symbols: _same_bits, _ref_routing_weights, test_fused_router_cells, test_routing_tail_cells
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/moe/routing_tail.py` added +89/-0 (89 lines); hunks: -0,0 +1,89; symbols: _selected_weights, supports_selected_weights, selected_weights_launch
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/moe/fused_router.py` added +88/-0 (88 lines); hunks: -0,0 +1,88; symbols: FusedRouter, __call__, reference, is_valid

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/moe/small_m_experts.py
@@ -0,0 +1,1486 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Small-batch NVFP4 routed experts: FC1 -> activation -> FC2 in one persistent swap-AB launch.
+This engine builds on ``PersistentMoeEngine`` in ``kernels/blackwell/moe_persistent_engine.py``.
+The five pipeline methods ``_setup``, ``_a_atoms``, ``load_a``, ``_b_stage``, and ``mma`` come from
+``kernels/blackwell/moe_nvfp4_engine.py``.
diff -- tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/ops/moe/test_modeling_v2_small_m_nvfp4_moe.py
@@ -0,0 +1,444 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Certified-cell and edge-case tests for SmallMNvfp4Moe and SmallMNvfp4PreQMoe."""
+from __future__ import annotations
+from collections.abc import Callable
+import pytest
diff -- tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/moe/small_m_nvfp4_moe.py
@@ -0,0 +1,272 @@
```

### PR #24016 - [None][perf] Add fused MTP embed+eh_norm single-format OpWrappers for Nemotron Shortcut

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/24016
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/dense/mtp_eh_norm.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/norm/mtp_embed_eh_norm.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/norm/mtp_embed_eh_norm_fp8.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/norm/mtp_embed_eh_norm_nvfp4.py`, `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/ops/norm/test_mtp_embed_eh_norm.py`; associated commits `f18465bdab8d`
- Generated inventory (not a manual audit): GitHub files API, 7 files, +931/-0, 938 patch lines available.

- `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/ops/norm/test_mtp_embed_eh_norm.py` added +344/-0 (344 lines); hunks: -0,0 +1,344; symbols: _unpack_e2m1, _swizzle_sf_indices, _scale_near_tie, _make_inputs
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/dense/mtp_eh_norm.py` added +275/-0 (275 lines); hunks: -0,0 +1,275; symbols: _rcp_approx, _padded_rows, _padded_scale_cols, _sf_offset
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/norm/mtp_embed_eh_norm_fp8.py` added +105/-0 (105 lines); hunks: -0,0 +1,105; symbols: MtpEmbedEhNormFp8, __call__, reference, is_valid
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/norm/mtp_embed_eh_norm_nvfp4.py` added +102/-0 (102 lines); hunks: -0,0 +1,102; symbols: MtpEmbedEhNormNvfp4, __call__, reference, is_valid
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/norm/mtp_embed_eh_norm.py` added +101/-0 (101 lines); hunks: -0,0 +1,101; symbols: _mtp_embed_eh_norm_ref, MtpEmbedEhNorm, __call__, reference

```diff
diff -- tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/ops/norm/test_mtp_embed_eh_norm.py
@@ -0,0 +1,344 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Contract and parity tests for MtpEmbedEhNorm, MtpEmbedEhNormFp8, and MtpEmbedEhNormNvfp4."""
+from __future__ import annotations
+from collections.abc import Callable
+import pytest
diff -- tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/dense/mtp_eh_norm.py
@@ -0,0 +1,275 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Triton kernel for fused MTP embedding lookup + dual RMSNorm + optional FP8/NVFP4 quantization."""
+from __future__ import annotations
+import torch
+import triton
diff -- tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/norm/mtp_embed_eh_norm_fp8.py
@@ -0,0 +1,105 @@
```

### PR #24013 - [None][perf] Add GDP replay, cuDNN chunked prefill, and coalesced causal conv1d for Nemotron Shortcut

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/24013
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/gdp_replay.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/ssm/gdp_chunked.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/ssm/gdp_conv_prefill.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/ssm/gdp_norm.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/ssm/gdp_recurrent.py` and 31 files; associated commits `c42bbb3bff73`
- Generated inventory (not a manual audit): GitHub files API, 31 files, +28907/-0, 13336 patch lines available.

- `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/ops/ssm/test_gdp_prefill_ops.py` added +1190/-0 (1190 lines); hunks: -0,0 +1,1190; symbols: test_gdp_ops_cells_and_cpu_contracts, test_gdp_replay_provider_vendor_lock_and_copy_sites, _broken_import, _missing_submod
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/ssm/gdp_chunked.py` added +723/-0 (723 lines); hunks: -0,0 +1,723; symbols: _resolve_cudnn_gdp_fwd, _gather_state_to_fp32_kernel, _scatter_fp32_to_state_kernel, _zero_fresh_states_kernel
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/ssm/gdp_conv_prefill.py` added +358/-0 (358 lines); hunks: -0,0 +1,358; symbols: _byte_range, tensors_overlap, _has_overlapping_conv_buffers, _causal_conv1d_w4_silu_kernel
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/ssm/gdp_replay_decode.py` added +299/-0 (299 lines); hunks: -0,0 +1,299; symbols: _resolve_gdp_replay_op, _l2_normalize, GdpReplayDecode, __call__
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/ssm/gdp_chunked.py` added +248/-0 (248 lines); hunks: -0,0 +1,248; symbols: GdpStateGatherFp32, __call__, reference, is_valid
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/ssm/gdp_norm.py` added +190/-0 (190 lines); hunks: -0,0 +1,190; symbols: _resolve_fast_gated_rmsnorm, _is_aligned_strided_bf16, _supports_cute_gated_rmsnorm, gdp_gated_rmsnorm_fast
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/ops/ssm/gdp_conv_prefill.py` added +156/-0 (156 lines); hunks: -0,0 +1,156; symbols: GdpConvPrefill, __call__, reference, is_valid
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/gdp_replay.py` added +137/-0 (137 lines); hunks: -0,0 +1,137; symbols: prepare_replay_weights, _warmup_row_counts, _replay, warmup_replay_decode

```diff
diff -- tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/ops/ssm/test_gdp_prefill_ops.py
@@ -0,0 +1,1190 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""CPU contract and CUDA parity tests for Nemotron Shortcut GDP prefill and replay ops."""
+from __future__ import annotations
+import importlib
+import inspect
diff -- tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/ssm/gdp_chunked.py
@@ -0,0 +1,723 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""cuDNN chunked GDP prefill and FP16/FP32 state transfer kernels."""
+from __future__ import annotations
+import importlib
+from collections.abc import Sequence
diff -- tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/ssm/gdp_conv_prefill.py
@@ -0,0 +1,358 @@
```

### PR #24017 - [None][perf] Add opt-in BreakableCUDAGraph support for Nemotron Shortcut mixed/prefill steps

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/24017
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/decoder.py`, `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/routing.py`, `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_breakable_prefill_graph.py`, `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_multimodal_frontend.py`, `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_routing.py`; associated commits `a5707c47d1bd`
- Generated inventory (not a manual audit): GitHub files API, 8 files, +1597/-70, 1874 patch lines available.

- `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_breakable_prefill_graph.py` added +1264/-0 (1264 lines); hunks: -0,0 +1,1264; symbols: test_prepare_bcg_step_and_break_tail_zeroing, test_mtp_forward_slices_padded_tokens_and_clears_bcg_state, _DummyEplb, forward_scope
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/decoder.py` modified +210/-56 (266 lines); hunks: -30,8 +30,14; -51,6 +57,28; symbols: _breakable_prefill_cuda_graph, _decode_left_uncompiled, _BcgStepState, forward
- `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_routing.py` modified +82/-6 (88 lines); hunks: -387,19 +387,91 @@ def test_rejects_torch_compile_and_piecewise_prefill(; -1003,6 +1075,10 @@ def test_routed_v2_target_declares_multimodal_feature_gat...; symbols: test_rejects_torch_compile_and_piecewise_prefill, test_accepts_breakable_prefill, test_rejects_incompatible_breakable_prefill_combinations, test_routed_v2_target_declares_multimodal_feature_gates
- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/routing.py` modified +20/-2 (22 lines); hunks: -11,7 +11,7; -408,6 +408,25 @@ def route(model_config: Any, llm_args: Any, compute_capabil...; symbols: route
- `tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_multimodal_frontend.py` modified +17/-2 (19 lines); hunks: -272,7 +272,7 @@ def test_chat_placeholder_and_disabled_encoder(; -286,7 +286,7 @@ def fake_decoder(**kw):; symbols: test_chat_placeholder_and_disabled_encoder, fake_decoder

```diff
diff -- tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_breakable_prefill_graph.py
@@ -0,0 +1,1264 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Unit tests for breakable prefill CUDA graph support on ShortcutForCausalLM."""
+from __future__ import annotations
+import contextlib
+from types import SimpleNamespace
diff -- tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/decoder.py
@@ -30,8 +30,14 @@
+from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import (
+    eager_on_graph,
+    is_in_breakable_cuda_graph,
+)
+from tensorrt_llm._torch.utils import get_moe_graph_padding
+from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend
diff -- tests/unittest/_torch/modeling_v2/models/nemotron_shortcut/test_routing.py
@@ -387,19 +387,91 @@ def test_rejects_torch_compile_and_piecewise_prefill(
```

### PR #24419 - [None][fix] Pass HAS_FP4_CVT=True to _e2m1x2 in Nemotron Shortcut MTP NVFP4 kernel

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/24419
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/dense/mtp_eh_norm.py`; associated commits `f28f31293cf0`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +1/-1, 9 patch lines available.

- `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/dense/mtp_eh_norm.py` modified +1/-1 (2 lines); hunks: -140,7 +140,7 @@ def _mtp_embed_eh_norm_kernel(; symbols: _mtp_embed_eh_norm_kernel

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/kernels/dense/mtp_eh_norm.py
@@ -140,7 +140,7 @@ def _mtp_embed_eh_norm_kernel(
-        codes = (_e2m1x2(v_even, v_odd) & 0xFF).to(tl.uint8)
+        codes = (_e2m1x2(v_even, v_odd, HAS_FP4_CVT=True) & 0xFF).to(tl.uint8)
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
