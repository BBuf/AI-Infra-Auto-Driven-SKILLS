# SGLang IBM Granite Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` | [#36286](https://github.com/sgl-project/sglang/pull/36286), [#36342](https://github.com/sgl-project/sglang/pull/36342), [#49600](https://github.com/sgl-project/sglang/pull/49600), [#54271](https://github.com/sgl-project/sglang/pull/54271), [#57938](https://github.com/sgl-project/sglang/pull/57938), [#58324](https://github.com/sgl-project/sglang/pull/58324) |
| `docs/src/snippets/configs/ibm-granite/granite-4.2-benchmarks.jsx` | [#36286](https://github.com/sgl-project/sglang/pull/36286) |
| `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` | [#36286](https://github.com/sgl-project/sglang/pull/36286), [#36342](https://github.com/sgl-project/sglang/pull/36342), [#47370](https://github.com/sgl-project/sglang/pull/47370), [#50798](https://github.com/sgl-project/sglang/pull/50798), [#54980](https://github.com/sgl-project/sglang/pull/54980), [#56777](https://github.com/sgl-project/sglang/pull/56777), [#57391](https://github.com/sgl-project/sglang/pull/57391), [#58324](https://github.com/sgl-project/sglang/pull/58324), [#58989](https://github.com/sgl-project/sglang/pull/58989) |
| `python/sglang/cli/_commands/ibm-granite--granite-4.2-30b.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106) |
| `python/sglang/cli/_commands/ibm-granite--granite-4.2-3b.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106) |
| `python/sglang/cli/_commands/ibm-granite--granite-4.2-8b.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106) |
| `python/sglang/srt/arg_groups/model_overrides/granitemoehybrid.py` | [#37087](https://github.com/sgl-project/sglang/pull/37087), [#40971](https://github.com/sgl-project/sglang/pull/40971) |
| `python/sglang/srt/configs/granitemoehybrid.py` | [#18040](https://github.com/sgl-project/sglang/pull/18040), [#30492](https://github.com/sgl-project/sglang/pull/30492), [#35794](https://github.com/sgl-project/sglang/pull/35794), [#43688](https://github.com/sgl-project/sglang/pull/43688), [#50804](https://github.com/sgl-project/sglang/pull/50804) |
| `python/sglang/srt/entrypoints/openai/transcription_adapters/granite_speech.py` | [#32611](https://github.com/sgl-project/sglang/pull/32611) |
| `python/sglang/srt/function_call/granite_toolcall_detector.py` | [#49600](https://github.com/sgl-project/sglang/pull/49600) |
| `python/sglang/srt/models/granite.py` | [#2437](https://github.com/sgl-project/sglang/pull/2437), [#2907](https://github.com/sgl-project/sglang/pull/2907), [#2964](https://github.com/sgl-project/sglang/pull/2964), [#3790](https://github.com/sgl-project/sglang/pull/3790), [#4686](https://github.com/sgl-project/sglang/pull/4686), [#8987](https://github.com/sgl-project/sglang/pull/8987), [#17784](https://github.com/sgl-project/sglang/pull/17784), [#25182](https://github.com/sgl-project/sglang/pull/25182), [#28567](https://github.com/sgl-project/sglang/pull/28567), [#35794](https://github.com/sgl-project/sglang/pull/35794), [#35921](https://github.com/sgl-project/sglang/pull/35921), [#37210](https://github.com/sgl-project/sglang/pull/37210), ... (17 total) |
| `python/sglang/srt/models/granitemoe.py` | [#7959](https://github.com/sgl-project/sglang/pull/7959), [#7966](https://github.com/sgl-project/sglang/pull/7966), [#8448](https://github.com/sgl-project/sglang/pull/8448), [#8849](https://github.com/sgl-project/sglang/pull/8849), [#17784](https://github.com/sgl-project/sglang/pull/17784), [#28567](https://github.com/sgl-project/sglang/pull/28567), [#35794](https://github.com/sgl-project/sglang/pull/35794), [#37210](https://github.com/sgl-project/sglang/pull/37210), [#37679](https://github.com/sgl-project/sglang/pull/37679), [#40638](https://github.com/sgl-project/sglang/pull/40638), [#40980](https://github.com/sgl-project/sglang/pull/40980), [#41289](https://github.com/sgl-project/sglang/pull/41289), ... (19 total) |
| `python/sglang/srt/models/granitemoehybrid.py` | [#15829](https://github.com/sgl-project/sglang/pull/15829), [#18040](https://github.com/sgl-project/sglang/pull/18040), [#25983](https://github.com/sgl-project/sglang/pull/25983), [#28567](https://github.com/sgl-project/sglang/pull/28567), [#35794](https://github.com/sgl-project/sglang/pull/35794), [#37210](https://github.com/sgl-project/sglang/pull/37210), [#40068](https://github.com/sgl-project/sglang/pull/40068), [#40638](https://github.com/sgl-project/sglang/pull/40638), [#41816](https://github.com/sgl-project/sglang/pull/41816), [#42306](https://github.com/sgl-project/sglang/pull/42306), [#42309](https://github.com/sgl-project/sglang/pull/42309), [#42312](https://github.com/sgl-project/sglang/pull/42312), ... (17 total) |
| `test/manual/ascend/llm_models/test_npu_granite_4_2_3b.py` | [#54341](https://github.com/sgl-project/sglang/pull/54341) |
| `test/manual/models/test_granite_moe_hybrid.py` | [#15829](https://github.com/sgl-project/sglang/pull/15829), [#38375](https://github.com/sgl-project/sglang/pull/38375) |
| `test/registered/unit/function_call/test_granite_toolcall_detector.py` | [#49600](https://github.com/sgl-project/sglang/pull/49600), [#53957](https://github.com/sgl-project/sglang/pull/53957) |
| `test/registered/unit/models/test_granitemoe_split_expert_loading.py` | [#37679](https://github.com/sgl-project/sglang/pull/37679), [#46481](https://github.com/sgl-project/sglang/pull/46481), [#51581](https://github.com/sgl-project/sglang/pull/51581), [#53957](https://github.com/sgl-project/sglang/pull/53957) |

## PR Coverage Summary

- Git timeline checked through [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3) on 2026-12-26
- Git-traced PRs: 61
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 61
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2024-12-11 | [#2437](https://github.com/sgl-project/sglang/pull/2437) | merged | Add support for IBM Granite 3.x models | `python/sglang/srt/models/granite.py` |
| 2025-01-17 | [#2907](https://github.com/sgl-project/sglang/pull/2907) | merged | feat: remove vllm distributed | `python/sglang/srt/models/granite.py` |
| 2025-01-18 | [#2964](https://github.com/sgl-project/sglang/pull/2964) | merged | feat: remove vllm get_rope | `python/sglang/srt/models/granite.py` |
| 2025-03-05 | [#3790](https://github.com/sgl-project/sglang/pull/3790) | merged | [QUANT] Add GPTQModel Dynamic Quantization + `lm_head` Quantization | `python/sglang/srt/models/granite.py` |
| 2025-04-08 | [#4686](https://github.com/sgl-project/sglang/pull/4686) | merged | Fix loading KV quantization scale; Enable modelopt kv cache | `python/sglang/srt/models/granite.py` |
| 2025-07-18 | [#7959](https://github.com/sgl-project/sglang/pull/7959) | merged | Feat: Support Granite 3.0 MoE in SGLang | `python/sglang/srt/models/granitemoe.py` |
| 2025-07-19 | [#7966](https://github.com/sgl-project/sglang/pull/7966) | merged | [1/N] MoE Refactor: refactor `select_experts` | `python/sglang/srt/models/granitemoe.py` |
| 2025-07-29 | [#8448](https://github.com/sgl-project/sglang/pull/8448) | merged | Support EPLB in FusedMoE | `python/sglang/srt/models/granitemoe.py` |
| 2025-08-09 | [#8987](https://github.com/sgl-project/sglang/pull/8987) | merged | Fix incorrect default get_hidden_dim logic | `python/sglang/srt/models/granite.py` |
| 2025-08-15 | [#8849](https://github.com/sgl-project/sglang/pull/8849) | merged | [6/N] MoE Refactor: Cleanup MoE-related configs | `python/sglang/srt/models/granitemoe.py` |
| 2026-02-15 | [#18040](https://github.com/sgl-project/sglang/pull/18040) | merged | Model: Support IBM Granite (Dense/Mamba + MoE) | `python/sglang/srt/models/granitemoehybrid.py`, `python/sglang/srt/configs/granitemoehybrid.py` |
| 2026-03-18 | [#17784](https://github.com/sgl-project/sglang/pull/17784) | merged | Upgrade transformers==5.3.0 | `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoe.py` |
| 2026-05-13 | [#25182](https://github.com/sgl-project/sglang/pull/25182) | merged | chore: add vLLM SPDX copyright headers to ported files | `python/sglang/srt/models/granite.py` |
| 2026-05-21 | [#25983](https://github.com/sgl-project/sglang/pull/25983) | merged | feat(model_runner): remove pool/backend refs from ForwardBatch via ForwardContext | `python/sglang/srt/models/granitemoehybrid.py` |
| 2026-05-26 | [#15829](https://github.com/sgl-project/sglang/pull/15829) | merged | [feat] Support `extra_buffer` in Mamba2-based models | `test/manual/models/test_granite_moe_hybrid.py`, `python/sglang/srt/models/granitemoehybrid.py` |
| 2026-06-18 | [#28567](https://github.com/sgl-project/sglang/pull/28567) | merged | Add get_parallel(): a structured accessor for parallel-topology state | `python/sglang/srt/models/granitemoehybrid.py`, `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoe.py` |
| 2026-07-09 | [#30492](https://github.com/sgl-project/sglang/pull/30492) | merged | [refactor] Adopt get_parallel() everywhere and close out the parallel wrapper surface | `python/sglang/srt/configs/granitemoehybrid.py` |
| 2026-08-19 | [#32611](https://github.com/sgl-project/sglang/pull/32611) | merged | Fix transcription & audio-understanding for ASR/audio/speech models | `python/sglang/srt/entrypoints/openai/transcription_adapters/granite_speech.py` |
| 2026-08-21 | [#35794](https://github.com/sgl-project/sglang/pull/35794) | merged | Add SGLang Granite SWA support via existing Granite models | `python/sglang/srt/models/granitemoe.py`, `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoehybrid.py` |
| 2026-08-22 | [#35921](https://github.com/sgl-project/sglang/pull/35921) | merged | [Fix] Read the granite sinks dtype from the exec bag, not the legacy global shim | `python/sglang/srt/models/granite.py` |
| 2026-08-25 | [#36286](https://github.com/sgl-project/sglang/pull/36286) | merged | docs(cookbook): add IBM Granite 4.2 cookbook | `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`, `docs/src/snippets/configs/ibm-granite/granite-4.2-benchmarks.jsx`, `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` |
| 2026-08-25 | [#36342](https://github.com/sgl-project/sglang/pull/36342) | merged | docs(cookbook): use auto parser resolution for Granite 4.2 | `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`, `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` |
| 2026-08-30 | [#37087](https://github.com/sgl-project/sglang/pull/37087) | merged | [Config] Round 5.2: the per-model declarations get their own modules | `python/sglang/srt/arg_groups/model_overrides/granitemoehybrid.py` |
| 2026-09-03 | [#37210](https://github.com/sgl-project/sglang/pull/37210) | merged | [CI][RFC] Replace black-jupyter with ruff-format | `python/sglang/srt/models/granitemoe.py`, `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoehybrid.py` |
| 2026-09-08 | [#38375](https://github.com/sgl-project/sglang/pull/38375) | merged | [Config] Retire get_global_server_args, and clear the deprecated flags that have a replacement | `test/manual/models/test_granite_moe_hybrid.py`, `python/sglang/srt/layers/moe/mega_moe.py`, `python/sglang/srt/layers/communicator.py` |
| 2026-09-12 | [#37679](https://github.com/sgl-project/sglang/pull/37679) | merged | [GraniteMoE] Load split per-expert quantized MoE weights | `test/registered/unit/models/test_granitemoe_split_expert_loading.py`, `python/sglang/srt/models/granitemoe.py` |
| 2026-09-19 | [#40068](https://github.com/sgl-project/sglang/pull/40068) | merged | Read process groups through the runtime context | `python/sglang/srt/models/granitemoehybrid.py` |
| 2026-09-23 | [#40971](https://github.com/sgl-project/sglang/pull/40971) | merged | [Refactor] Trim server configuration and runtime context comments | `python/sglang/srt/arg_groups/model_overrides/granitemoehybrid.py` |
| 2026-09-23 | [#40638](https://github.com/sgl-project/sglang/pull/40638) | merged | [Refactor] Read parallel placement in consumers | `python/sglang/srt/models/granitemoehybrid.py`, `python/sglang/srt/models/granitemoe.py` |
| 2026-09-29 | [#40980](https://github.com/sgl-project/sglang/pull/40980) | merged | [Fix] MoE: require TopK layer_id to ensure routed expert captures | `python/sglang/srt/models/granitemoe.py` |
| 2026-09-30 | [#41816](https://github.com/sgl-project/sglang/pull/41816) | merged | [Refactor] Add make_pp_layers so models stop handing their PP position down | `python/sglang/srt/models/granitemoehybrid.py` |
| 2026-10-03 | [#42306](https://github.com/sgl-project/sglang/pull/42306) | merged | [Fix] Jet-Nemotron build and Granite MoE hybrid final norm | `python/sglang/srt/models/granitemoehybrid.py` |
| 2026-10-03 | [#42309](https://github.com/sgl-project/sglang/pull/42309) | merged | [Refactor] Build the GLM-4, GLM-Image and Granite MoE hybrid decoders from stage boundaries | `python/sglang/srt/models/granitemoehybrid.py`, `python/sglang/srt/models/granitemoe.py` |
| 2026-10-03 | [#42312](https://github.com/sgl-project/sglang/pull/42312) | merged | [Refactor] Drop the reduction-skip mechanisms stage boundaries no longer use | `python/sglang/srt/models/granitemoehybrid.py` |
| 2026-10-04 | [#42481](https://github.com/sgl-project/sglang/pull/42481) | merged | [Refactor] Build layer stacks in order with append_stages | `python/sglang/srt/models/granitemoehybrid.py` |
| 2026-10-07 | [#42588](https://github.com/sgl-project/sglang/pull/42588) | merged | [Refactor] Retain process groups in parallel linear layers | `python/sglang/srt/models/granite.py` |
| 2026-10-10 | [#43460](https://github.com/sgl-project/sglang/pull/43460) | merged | [Refactor] Declare every model's stages from a shared function and drop the meta-device neighbour build | `python/sglang/srt/models/granitemoehybrid.py` |
| 2026-10-12 | [#43688](https://github.com/sgl-project/sglang/pull/43688) | merged | [Fix] Adapt to transformers 5.18 / 5.19 changes | `python/sglang/srt/configs/granitemoehybrid.py` |
| 2026-10-20 | [#44993](https://github.com/sgl-project/sglang/pull/44993) | merged | [Refactor] moe: Derive layer contracts from the selected quant method | `python/sglang/srt/models/granitemoe.py` |
| 2026-10-26 | [#46481](https://github.com/sgl-project/sglang/pull/46481) | merged | [Chore] ci: Update test est_time values | `test/registered/unit/models/test_granitemoe_split_expert_loading.py` |
| 2026-10-28 | [#41289](https://github.com/sgl-project/sglang/pull/41289) | merged | [Fix] compressed-tensors: Serve split-expert MXFP4 MoE via FP4 Marlin | `python/sglang/srt/models/granitemoe.py` |
| 2026-11-06 | [#48781](https://github.com/sgl-project/sglang/pull/48781) | merged | [Refactor] utils: Split `common.py` into topic modules and owner packages | `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoe.py`, `python/sglang/srt/models/granitemoehybrid.py` |
| 2026-11-06 | [#48827](https://github.com/sgl-project/sglang/pull/48827) | merged | [Refactor] utils: Keep sglang.srt and sglang.kernels off sglang.utils | `python/sglang/srt/models/granite.py` |
| 2026-11-13 | [#49600](https://github.com/sgl-project/sglang/pull/49600) | merged | [Feat] function_call: Add granite_toolcall_parser for Granite 4.2 | `python/sglang/srt/function_call/granite_toolcall_detector.py`, `test/registered/unit/function_call/test_granite_toolcall_detector.py`, `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` |
| 2026-11-15 | [#45898](https://github.com/sgl-project/sglang/pull/45898) | merged | [Fix] granitemoe: Declare packed_modules_mapping so per-projection quant targets match qkv_proj | `python/sglang/srt/models/granitemoe.py` |
| 2026-11-19 | [#50106](https://github.com/sgl-project/sglang/pull/50106) | merged | [Feat] cli: Export Cookbook commands for every config-driven LLM/VLM page | `python/sglang/cli/_commands/ibm-granite--granite-4.2-30b.json`, `python/sglang/cli/_commands/ibm-granite--granite-4.2-3b.json`, `python/sglang/cli/_commands/ibm-granite--granite-4.2-8b.json` |
| 2026-11-25 | [#50804](https://github.com/sgl-project/sglang/pull/50804) | merged | [Refactor] models: Fix silent failures and prune dead code in srt models and layers (2/4) | `python/sglang/srt/models/granitemoehybrid.py`, `python/sglang/srt/models/granite.py`, `python/sglang/srt/configs/granitemoehybrid.py` |
| 2026-11-30 | [#50798](https://github.com/sgl-project/sglang/pull/50798) | merged | [Doc] [Intel] cookbook: add validated Xeon recipes for 21 autoregressive models | `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` |
| 2026-11-30 | [#47370](https://github.com/sgl-project/sglang/pull/47370) | merged | [Doc] [XPU] Cookbook: Update to the cookbook for models supported by Intel Arc Pro B-Series GPUs | `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` |
| 2026-12-02 | [#54271](https://github.com/sgl-project/sglang/pull/54271) | merged | [Doc] cookbook: Browse models by modality and use case from page tags | `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` |
| 2026-12-05 | [#53957](https://github.com/sgl-project/sglang/pull/53957) | merged | [Chore] ci: Update test est_time values | `test/registered/unit/function_call/test_granite_toolcall_detector.py`, `test/registered/unit/models/test_granitemoe_split_expert_loading.py` |
| 2026-12-07 | [#56084](https://github.com/sgl-project/sglang/pull/56084) | merged | [Refactor] model_loader: Move WeightsMapper and AutoWeightsLoader out of models/utils.py | `python/sglang/srt/models/granitemoe.py` |
| 2026-12-09 | [#54980](https://github.com/sgl-project/sglang/pull/54980) | merged | [Doc] [Intel] cookbook: add validated Xeon recipes for 10 autoregressive and VLA models | `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` |
| 2026-12-12 | [#57391](https://github.com/sgl-project/sglang/pull/57391) | merged | [Refactor] benchmark: Rename the three entries and remove `offline_throughput` | `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`, `python/sglang/srt/models/torch_native_llama.py`, `python/sglang/srt/models/zaya.py` |
| 2026-12-14 | [#57938](https://github.com/sgl-project/sglang/pull/57938) | merged | [Doc] cookbook: Link recipe and directory tags to matching models | `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` |
| 2026-12-16 | [#51581](https://github.com/sgl-project/sglang/pull/51581) | merged | [Perf] moe: Load fused expert tensors in one copy | `test/registered/unit/models/test_granitemoe_split_expert_loading.py`, `python/sglang/srt/models/granitemoe.py` |
| 2026-12-17 | [#56777](https://github.com/sgl-project/sglang/pull/56777) | merged | [Doc] [Intel] cookbook: Add Intel Arc B-Series (BMG) configs for IFM Jais-3, K2-Horizon, and IBM Granite-4.2 | `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` |
| 2026-12-17 | [#58989](https://github.com/sgl-project/sglang/pull/58989) | merged | [Doc] cookbook: Deprecate legacy pickers, polish HIG layout, and clean website copy | `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` |
| 2026-12-18 | [#54341](https://github.com/sgl-project/sglang/pull/54341) | merged | [Test] [NPU] granite-4.2: Add NPU manual test and weight path | `test/manual/ascend/llm_models/test_npu_granite_4_2_3b.py` |
| 2026-12-19 | [#58324](https://github.com/sgl-project/sglang/pull/58324) | merged | [Doc] docker: Point docs at the per-family lmsysorg Docker Hub repos | `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`, `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx`, `python/sglang/srt/mem_cache/storage/flexkv/README.md` |
| 2026-12-20 | [#59086](https://github.com/sgl-project/sglang/pull/59086) | merged | [Refactor] kernels: Share SM120 MLA dispatch and speculative verification setup | `python/sglang/srt/models/granitemoehybrid.py`, `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoe.py` |

## Per-PR Diff Audit Cards

### PR #2437 - Add support for IBM Granite 3.x models

- Link: https://github.com/sgl-project/sglang/pull/2437
- Status/date: merged / 2024-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granite.py`; associated commits `993956c6b1e4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +562/-1, 615 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granite.py` added +517/-0 (517 lines); hunks: -0,0 +1,517; symbols: GraniteMLP, __init__, forward, GraniteAttention, touching `GraniteMLP, __init__, forward`.
- Code diff details:
  - `python/sglang/srt/models/granite.py` added +517/-0 (517 lines); hunks: -0,0 +1,517; symbols: GraniteMLP, __init__, forward, GraniteAttention
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granite.py
@@ -0,0 +1,517 @@
+# Copyright 2023-2024 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granite.py` added +517/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #2907 - feat: remove vllm distributed

- Link: https://github.com/sgl-project/sglang/pull/2907
- Status/date: merged / 2025-01-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granite.py`; associated commits `5dc54f1a627a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 45 files, +111/-102, 713 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granite.py` modified +1/-1 (2 lines); hunks: -22,9 +22,9.
- Code diff details:
  - `python/sglang/srt/models/granite.py` modified +1/-1 (2 lines); hunks: -22,9 +22,9
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granite.py
@@ -22,9 +22,9 @@
-from vllm.distributed import get_tensor_model_parallel_world_size
+from sglang.srt.distributed import get_tensor_model_parallel_world_size
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granite.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #2964 - feat: remove vllm get_rope

- Link: https://github.com/sgl-project/sglang/pull/2964
- Status/date: merged / 2025-01-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granite.py`; associated commits `2add697d7a5f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 30 files, +1026/-217, 1739 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granite.py` modified +1/-1 (2 lines); hunks: -22,7 +22,6; -36,6 +35,7.
- Code diff details:
  - `python/sglang/srt/models/granite.py` modified +1/-1 (2 lines); hunks: -22,7 +22,6; -36,6 +35,7
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granite.py
@@ -22,7 +22,6 @@
-from vllm.model_executor.layers.rotary_embedding import get_rope
@@ -36,6 +35,7 @@
+from sglang.srt.layers.rotary_embedding import get_rope
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granite.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3790 - [QUANT] Add GPTQModel Dynamic Quantization + `lm_head` Quantization

- Link: https://github.com/sgl-project/sglang/pull/3790
- Status/date: merged / 2025-03-05
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granite.py`; associated commits `56a724eba301`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 56 files, +1988/-282, 6516 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granite.py` modified +21/-9 (30 lines); hunks: -42,6 +42,7; -62,14 +63,14 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `python/sglang/srt/models/granite.py` modified +21/-9 (30 lines); hunks: -42,6 +42,7; -62,14 +63,14 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granite.py
@@ -42,6 +42,7 @@
+from sglang.srt.utils import add_prefix
@@ -62,14 +63,14 @@ def __init__(
-            prefix=f"{prefix}.gate_up_proj",
+            prefix=add_prefix("gate_up_proj", prefix),
-            prefix=f"{prefix}.down_proj",
+            prefix=add_prefix("down_proj", prefix),
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granite.py` modified +21/-9
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #4686 - Fix loading KV quantization scale; Enable modelopt kv cache

- Link: https://github.com/sgl-project/sglang/pull/4686
- Status/date: merged / 2025-04-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granite.py`; associated commits `2695ab053754`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 38 files, +153/-78, 692 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granite.py` modified +1/-0 (1 lines); hunks: -158,6 +158,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/granite.py` modified +1/-0 (1 lines); hunks: -158,6 +158,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granite.py
@@ -158,6 +158,7 @@ def __init__(
+            quant_config=quant_config,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granite.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #7959 - Feat: Support Granite 3.0 MoE in SGLang

- Link: https://github.com/sgl-project/sglang/pull/7959
- Status/date: merged / 2025-07-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granitemoe.py`; associated commits `8a3235570403`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +381/-0, 386 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granitemoe.py` added +379/-0 (379 lines); hunks: -0,0 +1,379; symbols: GraniteMoeMoE, __init__, forward, GraniteMoeAttention, touching `GraniteMoeMoE, __init__, forward`.
- Code diff details:
  - `python/sglang/srt/models/granitemoe.py` added +379/-0 (379 lines); hunks: -0,0 +1,379; symbols: GraniteMoeMoE, __init__, forward, GraniteMoeAttention
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granitemoe.py
@@ -0,0 +1,379 @@
+"""Inference-only GraniteMoe model."""
+from typing import Iterable, Optional
+import torch
+from torch import nn
+from transformers import GraniteConfig
+from sglang.srt.distributed import get_tensor_model_parallel_world_size
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granitemoe.py` added +379/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #7966 - [1/N] MoE Refactor: refactor `select_experts`

- Link: https://github.com/sgl-project/sglang/pull/7966
- Status/date: merged / 2025-07-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granitemoe.py`; associated commits `15ad6c908670`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 39 files, +557/-872, 2848 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granitemoe.py` modified +8/-2 (10 lines); hunks: -15,6 +15,7; -60,14 +61,18 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `python/sglang/srt/models/granitemoe.py` modified +8/-2 (10 lines); hunks: -15,6 +15,7; -60,14 +61,18 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granitemoe.py
@@ -15,6 +15,7 @@
+from sglang.srt.layers.moe.topk import TopK
@@ -60,14 +61,18 @@ def __init__(
+        self.topk = TopK(
+            top_k=top_k,
+            renormalize=True,
+        )
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granitemoe.py` modified +8/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #8448 - Support EPLB in FusedMoE

- Link: https://github.com/sgl-project/sglang/pull/8448
- Status/date: merged / 2025-07-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granitemoe.py`; associated commits `9effeb5bddf2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +107/-11, 407 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granitemoe.py` modified +3/-0 (3 lines); hunks: -43,6 +43,7 @@ def __init__(; -71,6 +72,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/granitemoe.py` modified +3/-0 (3 lines); hunks: -43,6 +43,7 @@ def __init__(; -71,6 +72,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granitemoe.py
@@ -43,6 +43,7 @@ def __init__(
+        layer_id: int,
@@ -71,6 +72,7 @@ def __init__(
+            layer_id=layer_id,
@@ -203,6 +205,7 @@ def __init__(
+            layer_id=layer_id,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granitemoe.py` modified +3/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #8987 - Fix incorrect default get_hidden_dim logic

- Link: https://github.com/sgl-project/sglang/pull/8987
- Status/date: merged / 2025-08-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granite.py`; associated commits `6e2151183b69`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +36/-143, 236 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granite.py` modified +0/-25 (25 lines); hunks: -363,31 +363,6 @@ def forward(; symbols: forward, get_hidden_dim, get_module_name, get_module_name_from_weight_name, touching `forward, get_hidden_dim, get_module_name`.
- Code diff details:
  - `python/sglang/srt/models/granite.py` modified +0/-25 (25 lines); hunks: -363,31 +363,6 @@ def forward(; symbols: forward, get_hidden_dim, get_module_name, get_module_name_from_weight_name
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granite.py
@@ -363,31 +363,6 @@ def forward(
-    def get_hidden_dim(self, module_name):
-        # return input_dim, output_dim
-        if module_name in ["q_proj", "o_proj", "qkv_proj"]:
-            return self.config.hidden_size, self.config.hidden_size
-        elif module_name in ["kv_proj"]:
-            return self.config.hidden_size, self.config.hidden_size // (
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granite.py` modified +0/-25
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #8849 - [6/N] MoE Refactor: Cleanup MoE-related configs

- Link: https://github.com/sgl-project/sglang/pull/8849
- Status/date: merged / 2025-08-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granitemoe.py`; associated commits `295895120df4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 69 files, +958/-1039, 4640 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granitemoe.py` modified +0/-1 (1 lines); hunks: -76,7 +76,6 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/granitemoe.py` modified +0/-1 (1 lines); hunks: -76,7 +76,6 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granitemoe.py
@@ -76,7 +76,6 @@ def __init__(
-            tp_size=tp_size,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granitemoe.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #18040 - Model: Support IBM Granite (Dense/Mamba + MoE)

- Link: https://github.com/sgl-project/sglang/pull/18040
- Status/date: merged / 2026-02-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/configs/granitemoehybrid.py`, `python/sglang/srt/models/granitemoehybrid.py`; associated commits `1ce3420784c2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +1072/-0, 1134 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granitemoehybrid.py` added +737/-0 (737 lines); hunks: -0,0 +1,737; symbols: GraniteMoeSharedMLP, __init__, forward, GraniteMoeHybridMambaDecoderLayer, touching `GraniteMoeSharedMLP, __init__, forward`; `python/sglang/srt/configs/granitemoehybrid.py` added +301/-0 (301 lines); hunks: -0,0 +1,301; symbols: GraniteMoeHybridConfig, to, __init__, mamba_layer_ids, touching `GraniteMoeHybridConfig, to, __init__`.
- Code diff details:
  - `python/sglang/srt/models/granitemoehybrid.py` added +737/-0 (737 lines); hunks: -0,0 +1,737; symbols: GraniteMoeSharedMLP, __init__, forward, GraniteMoeHybridMambaDecoderLayer
  - `python/sglang/srt/configs/granitemoehybrid.py` added +301/-0 (301 lines); hunks: -0,0 +1,301; symbols: GraniteMoeHybridConfig, to, __init__, mamba_layer_ids
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granitemoehybrid.py
@@ -0,0 +1,737 @@
+from typing import Iterable, Optional
+import torch
+from torch import nn
+from transformers.models.granitemoeshared import GraniteMoeSharedConfig
+from sglang.srt.configs.granitemoehybrid import GraniteMoeHybridConfig
+from sglang.srt.distributed import get_pp_group, get_tensor_model_parallel_world_size
diff -- python/sglang/srt/configs/granitemoehybrid.py
@@ -0,0 +1,301 @@
+# coding=utf-8
+# Copyright 2025 IBM and the HuggingFace Inc. team. All rights reserved.
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granitemoehybrid.py` added +737/-0; `python/sglang/srt/configs/granitemoehybrid.py` added +301/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granitemoehybrid.py`, `python/sglang/srt/configs/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #17784 - Upgrade transformers==5.3.0

- Link: https://github.com/sgl-project/sglang/pull/17784
- Status/date: merged / 2026-03-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoe.py`; associated commits `d1e95af28206`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 95 files, +1136/-343, 2752 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granite.py` modified +2/-2 (4 lines); hunks: -187,8 +187,8 @@ def __init__(; symbols: __init__, touching `__init__`; `python/sglang/srt/models/granitemoe.py` modified +1/-1 (2 lines); hunks: -187,7 +187,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/granite.py` modified +2/-2 (4 lines); hunks: -187,8 +187,8 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/granitemoe.py` modified +1/-1 (2 lines); hunks: -187,7 +187,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granite.py
@@ -187,8 +187,8 @@ def __init__(
-        rope_theta = getattr(config, "rope_theta", 10000)
-        rope_scaling = getattr(config, "rope_scaling", None)
+        rope_theta = config.rope_parameters["rope_theta"]
+        rope_scaling = config.rope_parameters
diff -- python/sglang/srt/models/granitemoe.py
@@ -187,7 +187,7 @@ def __init__(
-        rope_theta = getattr(config, "rope_theta", 10000)
+        rope_theta = config.rope_parameters["rope_theta"]
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granite.py` modified +2/-2; `python/sglang/srt/models/granitemoe.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #25182 - chore: add vLLM SPDX copyright headers to ported files

- Link: https://github.com/sgl-project/sglang/pull/25182
- Status/date: merged / 2026-05-13
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granite.py`; associated commits `0a2615df24a2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 136 files, +255/-0, 872 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granite.py` modified +3/-0 (3 lines); hunks: -1,3 +1,6.
- Code diff details:
  - `python/sglang/srt/models/granite.py` modified +3/-0 (3 lines); hunks: -1,3 +1,6
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granite.py
@@ -1,3 +1,6 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granite.py` modified +3/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #25983 - feat(model_runner): remove pool/backend refs from ForwardBatch via ForwardContext

- Link: https://github.com/sgl-project/sglang/pull/25983
- Status/date: merged / 2026-05-21
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granitemoehybrid.py`; associated commits `c5251a98a9d4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 77 files, +1227/-905, 5236 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granitemoehybrid.py` modified +2/-1 (3 lines); hunks: -29,6 +29,7; -139,7 +140,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/granitemoehybrid.py` modified +2/-1 (3 lines); hunks: -29,6 +29,7; -139,7 +140,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granitemoehybrid.py
@@ -29,6 +29,7 @@
+from sglang.srt.model_executor.forward_context import get_attn_backend
@@ -139,7 +140,7 @@ def forward(
-        attn_backend = forward_batch.attn_backend
+        attn_backend = get_attn_backend()
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granitemoehybrid.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #15829 - [feat] Support `extra_buffer` in Mamba2-based models

- Link: https://github.com/sgl-project/sglang/pull/15829
- Status/date: merged / 2026-05-26
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granitemoehybrid.py`, `test/manual/models/test_granite_moe_hybrid.py`; associated commits `e958f4561f93`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +405/-130, 965 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/manual/models/test_granite_moe_hybrid.py` added +33/-0 (33 lines); hunks: -0,0 +1,33; symbols: TestGraniteMoeHybrid, TestGraniteMoeHybridExtraBuffer, touching `TestGraniteMoeHybrid, TestGraniteMoeHybridExtraBuffer`; `python/sglang/srt/models/granitemoehybrid.py` modified +1/-0 (1 lines); hunks: -148,6 +148,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `test/manual/models/test_granite_moe_hybrid.py` added +33/-0 (33 lines); hunks: -0,0 +1,33; symbols: TestGraniteMoeHybrid, TestGraniteMoeHybridExtraBuffer
  - `python/sglang/srt/models/granitemoehybrid.py` modified +1/-0 (1 lines); hunks: -148,6 +148,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- test/manual/models/test_granite_moe_hybrid.py
@@ -0,0 +1,33 @@
+import unittest
+from sglang.test.kits.eval_accuracy_kit import GSM8KMixin
+from sglang.test.kits.kl_divergence_kit import KLDivergenceMixin
+from sglang.test.kits.prefix_cache_branching_kit import PrefixCacheBranchingMixin
+from sglang.test.server_fixtures.default_fixture import DefaultServerBase
+GRANITE_MOE_HYBRID_MODEL = "ibm-granite/granite-4.0-h-micro"
diff -- python/sglang/srt/models/granitemoehybrid.py
@@ -148,6 +148,7 @@ def forward(
+            forward_batch=forward_batch,
```

- Extracted files (not manually reviewed):
  - tests: `test/manual/models/test_granite_moe_hybrid.py` added +33/-0
  - runtime: `python/sglang/srt/models/granitemoehybrid.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `test/manual/models/test_granite_moe_hybrid.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #28567 - Add get_parallel(): a structured accessor for parallel-topology state

- Link: https://github.com/sgl-project/sglang/pull/28567
- Status/date: merged / 2026-06-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoe.py`, `python/sglang/srt/models/granitemoehybrid.py`; associated commits `53318911cab4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 184 files, +1865/-1727, 8932 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granitemoehybrid.py` modified +5/-4 (9 lines); hunks: -5,7 +5,7; -32,6 +32,7; symbols: __init__, touching `__init__`; `python/sglang/srt/models/granite.py` modified +2/-2 (4 lines); hunks: -26,7 +26,6; -45,6 +44,7; symbols: __init__, touching `__init__`; `python/sglang/srt/models/granitemoe.py` modified +2/-2 (4 lines); hunks: -6,7 +6,6; -26,6 +25,7; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/granitemoehybrid.py` modified +5/-4 (9 lines); hunks: -5,7 +5,7; -32,6 +32,7; symbols: __init__
  - `python/sglang/srt/models/granite.py` modified +2/-2 (4 lines); hunks: -26,7 +26,6; -45,6 +44,7; symbols: __init__
  - `python/sglang/srt/models/granitemoe.py` modified +2/-2 (4 lines); hunks: -6,7 +6,6; -26,6 +25,7; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granitemoehybrid.py
@@ -5,7 +5,7 @@
-from sglang.srt.distributed import get_pp_group, get_tensor_model_parallel_world_size
+from sglang.srt.distributed import get_pp_group
@@ -32,6 +32,7 @@
+from sglang.srt.runtime_context import get_parallel
@@ -112,7 +113,7 @@ def __init__(
-                tp_size=get_tensor_model_parallel_world_size(),
diff -- python/sglang/srt/models/granite.py
@@ -26,7 +26,6 @@
-from sglang.srt.distributed import get_tensor_model_parallel_world_size
@@ -45,6 +44,7 @@
+from sglang.srt.runtime_context import get_parallel
@@ -106,7 +106,7 @@ def __init__(
-        tp_size = get_tensor_model_parallel_world_size()
+        tp_size = get_parallel().tp_size
diff -- python/sglang/srt/models/granitemoe.py
@@ -6,7 +6,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granitemoehybrid.py` modified +5/-4; `python/sglang/srt/models/granite.py` modified +2/-2; `python/sglang/srt/models/granitemoe.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granitemoehybrid.py`, `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #30492 - [refactor] Adopt get_parallel() everywhere and close out the parallel wrapper surface

- Link: https://github.com/sgl-project/sglang/pull/30492
- Status/date: merged / 2026-07-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/configs/granitemoehybrid.py`; associated commits `e703f9e566a6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 71 files, +341/-415, 2483 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/configs/granitemoehybrid.py` modified +2/-2 (4 lines); hunks: -18,6 +18,7; -287,10 +288,9 @@ def full_attention_layer_ids(self):; symbols: full_attention_layer_ids, mamba2_cache_params, touching `full_attention_layer_ids, mamba2_cache_params`.
- Code diff details:
  - `python/sglang/srt/configs/granitemoehybrid.py` modified +2/-2 (4 lines); hunks: -18,6 +18,7; -287,10 +288,9 @@ def full_attention_layer_ids(self):; symbols: full_attention_layer_ids, mamba2_cache_params
- Key code excerpts:

```diff
diff -- python/sglang/srt/configs/granitemoehybrid.py
@@ -18,6 +18,7 @@
+from sglang.srt.runtime_context import get_parallel
@@ -287,10 +288,9 @@ def full_attention_layer_ids(self):
-        from sglang.srt.layers.dp_attention import get_attention_tp_size
-            tp_world_size=get_attention_tp_size(),
+            tp_world_size=get_parallel().attn_tp_size,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/configs/granitemoehybrid.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/configs/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32611 - Fix transcription & audio-understanding for ASR/audio/speech models

- Link: https://github.com/sgl-project/sglang/pull/32611
- Status/date: merged / 2026-08-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/entrypoints/openai/transcription_adapters/granite_speech.py`; associated commits `3e5ce26c2dab`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +610/-16, 730 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/entrypoints/openai/transcription_adapters/granite_speech.py` added +63/-0 (63 lines); hunks: -0,0 +1,63; symbols: GraniteSpeechAdapter, build_sampling_params, build_verbose_response, touching `GraniteSpeechAdapter, build_sampling_params, build_verbose_response`.
- Code diff details:
  - `python/sglang/srt/entrypoints/openai/transcription_adapters/granite_speech.py` added +63/-0 (63 lines); hunks: -0,0 +1,63; symbols: GraniteSpeechAdapter, build_sampling_params, build_verbose_response
- Key code excerpts:

```diff
diff -- python/sglang/srt/entrypoints/openai/transcription_adapters/granite_speech.py
@@ -0,0 +1,63 @@
+from __future__ import annotations
+from sglang.srt.entrypoints.openai.protocol import (
+    TranscriptionRequest,
+    TranscriptionUsage,
+    TranscriptionVerboseResponse,
+)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/entrypoints/openai/transcription_adapters/granite_speech.py` added +63/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/entrypoints/openai/transcription_adapters/granite_speech.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #35794 - Add SGLang Granite SWA support via existing Granite models

- Link: https://github.com/sgl-project/sglang/pull/35794
- Status/date: merged / 2026-08-21
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/configs/granitemoehybrid.py`, `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoe.py`, `python/sglang/srt/models/granitemoehybrid.py`; associated commits `70983bd7dbd5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +232/-124, 622 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granitemoe.py` modified +134/-51 (185 lines); hunks: -1,13 +1,15; -25,9 +27,32; symbols: granitemoe_split_expert_weights, GraniteMoeMoE, forward, GraniteMoeSharedMLP, touching `granitemoe_split_expert_weights, GraniteMoeMoE, forward`; `python/sglang/srt/models/granite.py` modified +61/-17 (78 lines); hunks: -24,7 +24,7; -43,13 +43,44; symbols: granite_layer_attn_params, build_attention_sinks, GraniteMLP, __init__, touching `granite_layer_attn_params, build_attention_sinks, GraniteMLP`; `python/sglang/srt/models/granitemoehybrid.py` modified +2/-48 (50 lines); hunks: -2,22 +2,16; -35,47 +29,7; symbols: GraniteMoeSharedMLP, __init__, forward, GraniteMoeHybridMambaDecoderLayer, touching `GraniteMoeSharedMLP, __init__, forward`; `python/sglang/srt/configs/granitemoehybrid.py` modified +11/-1 (12 lines); hunks: -26,6 +26,12; -186,7 +192,7 @@ def __init__(; symbols: _to_sglang_layer_types, GraniteMoeHybridConfig, to, __init__, touching `_to_sglang_layer_types, GraniteMoeHybridConfig, to`.
- Code diff details:
  - `python/sglang/srt/models/granitemoe.py` modified +134/-51 (185 lines); hunks: -1,13 +1,15; -25,9 +27,32; symbols: granitemoe_split_expert_weights, GraniteMoeMoE, forward, GraniteMoeSharedMLP
  - `python/sglang/srt/models/granite.py` modified +61/-17 (78 lines); hunks: -24,7 +24,7; -43,13 +43,44; symbols: granite_layer_attn_params, build_attention_sinks, GraniteMLP, __init__
  - `python/sglang/srt/models/granitemoehybrid.py` modified +2/-48 (50 lines); hunks: -2,22 +2,16; -35,47 +29,7; symbols: GraniteMoeSharedMLP, __init__, forward, GraniteMoeHybridMambaDecoderLayer
  - `python/sglang/srt/configs/granitemoehybrid.py` modified +11/-1 (12 lines); hunks: -26,6 +26,12; -186,7 +192,7 @@ def __init__(; symbols: _to_sglang_layer_types, GraniteMoeHybridConfig, to, __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granitemoe.py
@@ -1,13 +1,15 @@
-from typing import Iterable, Optional
+from typing import Iterable, Iterator, Optional
+from sglang.srt.layers.activation import SiluAndMul
+    MergedColumnParallelLinear,
@@ -25,9 +27,32 @@
+from sglang.srt.models.granite import build_attention_sinks, granite_layer_attn_params
diff -- python/sglang/srt/models/granite.py
@@ -24,7 +24,7 @@
-from transformers import GraniteConfig
+from transformers import GraniteConfig, PretrainedConfig
@@ -43,13 +43,44 @@
-from sglang.srt.model_loader.weight_utils import default_weight_loader
+from sglang.srt.model_loader.weight_utils import (
+    default_weight_loader,
diff -- python/sglang/srt/models/granitemoehybrid.py
@@ -2,22 +2,16 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granitemoe.py` modified +134/-51; `python/sglang/srt/models/granite.py` modified +61/-17; `python/sglang/srt/models/granitemoehybrid.py` modified +2/-48; `python/sglang/srt/configs/granitemoehybrid.py` modified +11/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granitemoe.py`, `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #35921 - [Fix] Read the granite sinks dtype from the exec bag, not the legacy global shim

- Link: https://github.com/sgl-project/sglang/pull/35921
- Status/date: merged / 2026-08-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granite.py`; associated commits `0ee3749e07a8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +5/-4, 23 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granite.py` modified +5/-4 (9 lines); hunks: -47,8 +47,7; -74,8 +73,10 @@ def granite_layer_attn_params(; symbols: granite_layer_attn_params, build_attention_sinks, touching `granite_layer_attn_params, build_attention_sinks`.
- Code diff details:
  - `python/sglang/srt/models/granite.py` modified +5/-4 (9 lines); hunks: -47,8 +47,7; -74,8 +73,10 @@ def granite_layer_attn_params(; symbols: granite_layer_attn_params, build_attention_sinks
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granite.py
@@ -47,8 +47,7 @@
-from sglang.srt.runtime_context import get_parallel
-from sglang.srt.server_args import get_global_server_args
+from sglang.srt.runtime_context import get_exec, get_parallel
@@ -74,8 +73,10 @@ def granite_layer_attn_params(
-    # trtllm_mha requires float32 sinks, other backends use bfloat16.
-    attn_backend = get_global_server_args().attention_backend
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granite.py` modified +5/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #36286 - docs(cookbook): add IBM Granite 4.2 cookbook

- Link: https://github.com/sgl-project/sglang/pull/36286
- Status/date: merged / 2026-08-25
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx`, `docs/src/snippets/configs/ibm-granite/granite-4.2-benchmarks.jsx`, `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`; associated commits `b760f7fb1949`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +545/-0, 562 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` added +192/-0 (192 lines); hunks: -0,0 +1,192; `docs/src/snippets/configs/ibm-granite/granite-4.2-benchmarks.jsx` added +110/-0 (110 lines); hunks: -0,0 +1,110; `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` added +231/-0 (231 lines); hunks: -0,0 +1,231.
- Code diff details:
  - `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` added +192/-0 (192 lines); hunks: -0,0 +1,192
  - `docs/src/snippets/configs/ibm-granite/granite-4.2-benchmarks.jsx` added +110/-0 (110 lines); hunks: -0,0 +1,110
  - `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` added +231/-0 (231 lines); hunks: -0,0 +1,231
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/ibm-granite/granite-4.2.jsx
@@ -0,0 +1,192 @@
+export const config = {
+  modelName: "Granite 4.2",
+  latencyPercentile: "P50",
+  supportedHardware: ["h200", "b200"],
+  variants: [
+    { id: "3b", label: "3B", subtitle: "Dense" },
diff -- docs/src/snippets/configs/ibm-granite/granite-4.2-benchmarks.jsx
@@ -0,0 +1,110 @@
+export const benchmarks = [
+  {
+    match: { hw: "h200", variant: "3b", quant: "bf16", strategy: "balanced", nodes: "single" },
+    sglang_version: "d59c1ddf7",
+    speed: [
+      {
diff -- docs/cookbook/autoregressive/IBM/Granite-4.2.mdx
@@ -0,0 +1,231 @@
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` added +192/-0; `docs/src/snippets/configs/ibm-granite/granite-4.2-benchmarks.jsx` added +110/-0; `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` added +231/-0
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`, `docs/src/snippets/configs/ibm-granite/granite-4.2-benchmarks.jsx`, `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #36342 - docs(cookbook): use auto parser resolution for Granite 4.2

- Link: https://github.com/sgl-project/sglang/pull/36342
- Status/date: merged / 2026-08-25
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx`, `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`; associated commits `99c02d71b170`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +16/-16, 88 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +14/-14 (28 lines); hunks: -70,8 +70,8 @@ export const config = {; -112,8 +112,8 @@ export const config = {; `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` modified +2/-2 (4 lines); hunks: -99,8 +99,8 @@ import { Playground } from "/src/snippets/_playground.jsx";.
- Code diff details:
  - `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +14/-14 (28 lines); hunks: -70,8 +70,8 @@ export const config = {; -112,8 +112,8 @@ export const config = {
  - `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` modified +2/-2 (4 lines); hunks: -99,8 +99,8 @@ import { Playground } from "/src/snippets/_playground.jsx";
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/ibm-granite/granite-4.2.jsx
@@ -70,8 +70,8 @@ export const config = {
-        { id: "reasoning", label: "Reasoning Parser", flag: "--reasoning-parser nemotron_3" },
-        { id: "toolCall", label: "Tool Call Parser", flag: "--tool-call-parser qwen3_coder" },
+        { id: "reasoning", label: "Reasoning Parser", flag: "--reasoning-parser auto" },
+        { id: "toolCall", label: "Tool Call Parser", flag: "--tool-call-parser auto" },
@@ -112,8 +112,8 @@ export const config = {
-        "--reasoning-parser nemotron_3",
diff -- docs/cookbook/autoregressive/IBM/Granite-4.2.mdx
@@ -99,8 +99,8 @@ import { Playground } from "/src/snippets/_playground.jsx";
-- **Reasoning parser.** Launch with `--reasoning-parser nemotron_3` so OpenAI-compatible responses separate the trace into `message.reasoning_content` and the answer into `message
-- **Tool-call parser.** Launch with `--tool-call-parser qwen3_coder` so tool requests are returned through `message.tool_calls`. Without it, raw `<tool_call>` markup stays in `mes
+- **Reasoning parser.** Launch with `--reasoning-parser auto`, which resolves to `nemotron_3` for these checkpoints, so OpenAI-compatible responses separate the trace into `messag
+- **Tool-call parser.** Launch with `--tool-call-parser auto`, which resolves to `qwen3_coder` for these checkpoints, so tool requests are returned through `message.tool_calls`. W
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +14/-14; `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` modified +2/-2
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`, `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #37087 - [Config] Round 5.2: the per-model declarations get their own modules

- Link: https://github.com/sgl-project/sglang/pull/37087
- Status/date: merged / 2026-08-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/model_overrides/granitemoehybrid.py`; associated commits `e51a3ae65e34`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 44 files, +2898/-1730, 5205 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/arg_groups/model_overrides/granitemoehybrid.py` added +23/-0 (23 lines); hunks: -0,0 +1,23; symbols: _granite_moe_hybrid_overrides, touching `_granite_moe_hybrid_overrides`.
- Code diff details:
  - `python/sglang/srt/arg_groups/model_overrides/granitemoehybrid.py` added +23/-0 (23 lines); hunks: -0,0 +1,23; symbols: _granite_moe_hybrid_overrides
- Key code excerpts:

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/granitemoehybrid.py
@@ -0,0 +1,23 @@
+"""Config-time override declarations for granitemoehybrid.
+Architectures: GraniteMoeHybridForCausalLM.
+"""
+from typing import Any
+from sglang.srt.arg_groups.model_override_base import (
+    _register_for,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/arg_groups/model_overrides/granitemoehybrid.py` added +23/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/arg_groups/model_overrides/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #37210 - [CI][RFC] Replace black-jupyter with ruff-format

- Link: https://github.com/sgl-project/sglang/pull/37210
- Status/date: merged / 2026-09-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoe.py`, `python/sglang/srt/models/granitemoehybrid.py`; associated commits `28262c20df6f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1411 files, +7767/-8177, 38144 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granitemoe.py` modified +0/-5 (5 lines); hunks: -115,7 +115,6 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; -155,7 +154,6 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; symbols: forward, GraniteMoeSharedMLP, __init__, GraniteMoeAttention, touching `forward, GraniteMoeSharedMLP, __init__`; `python/sglang/srt/models/granite.py` modified +1/-2 (3 lines); hunks: -109,8 +109,7 @@ def __init__(; symbols: __init__, touching `__init__`; `python/sglang/srt/models/granitemoehybrid.py` modified +0/-1 (1 lines); hunks: -179,7 +179,6 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/granitemoe.py` modified +0/-5 (5 lines); hunks: -115,7 +115,6 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; -155,7 +154,6 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; symbols: forward, GraniteMoeSharedMLP, __init__, GraniteMoeAttention
  - `python/sglang/srt/models/granite.py` modified +1/-2 (3 lines); hunks: -109,8 +109,7 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/granitemoehybrid.py` modified +0/-1 (1 lines); hunks: -179,7 +179,6 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granitemoe.py
@@ -115,7 +115,6 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
@@ -155,7 +154,6 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
@@ -254,7 +252,6 @@ def forward(
@@ -333,7 +330,6 @@ def forward(
@@ -389,7 +385,6 @@ def forward(
diff -- python/sglang/srt/models/granite.py
@@ -109,8 +109,7 @@ def __init__(
-                f"Unsupported activation: {hidden_act}. "
-                "Only silu is supported for now."
+                f"Unsupported activation: {hidden_act}. Only silu is supported for now."
diff -- python/sglang/srt/models/granitemoehybrid.py
@@ -179,7 +179,6 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granitemoe.py` modified +0/-5; `python/sglang/srt/models/granite.py` modified +1/-2; `python/sglang/srt/models/granitemoehybrid.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granitemoe.py`, `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #38375 - [Config] Retire get_global_server_args, and clear the deprecated flags that have a replacement

- Link: https://github.com/sgl-project/sglang/pull/38375
- Status/date: merged / 2026-09-08
- Trace source: `git log --name-only -- <model-files>` found it through `test/manual/models/test_granite_moe_hybrid.py`; associated commits `db272201a2db`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 213 files, +626/-893, 4500 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/manual/models/test_granite_moe_hybrid.py` modified +1/-1 (2 lines); hunks: -24,7 +24,7 @@ class TestGraniteMoeHybridExtraBuffer(; symbols: TestGraniteMoeHybridExtraBuffer, touching `TestGraniteMoeHybridExtraBuffer`; `python/sglang/srt/layers/moe/mega_moe.py` modified +2/-2 (4 lines); hunks: -224,8 +224,8 @@ def _run_mega_routed(; symbols: _run_mega_routed, touching `_run_mega_routed`; `python/sglang/srt/layers/communicator.py` modified +1/-1 (2 lines); hunks: -1378,7 +1378,7 @@ def _gather_hidden_states_and_residual_moe(; symbols: _gather_hidden_states_and_residual_moe, touching `_gather_hidden_states_and_residual_moe`; `python/sglang/srt/layers/radix_attention.py` modified +1/-1 (2 lines); hunks: -314,7 +314,7 @@ def _unified_attention_with_output_impl(; symbols: _unified_attention_with_output_impl, touching `_unified_attention_with_output_impl`.
- Code diff details:
  - `test/manual/models/test_granite_moe_hybrid.py` modified +1/-1 (2 lines); hunks: -24,7 +24,7 @@ class TestGraniteMoeHybridExtraBuffer(; symbols: TestGraniteMoeHybridExtraBuffer
  - `python/sglang/srt/layers/moe/mega_moe.py` modified +2/-2 (4 lines); hunks: -224,8 +224,8 @@ def _run_mega_routed(; symbols: _run_mega_routed
  - `python/sglang/srt/layers/communicator.py` modified +1/-1 (2 lines); hunks: -1378,7 +1378,7 @@ def _gather_hidden_states_and_residual_moe(; symbols: _gather_hidden_states_and_residual_moe
  - `python/sglang/srt/layers/radix_attention.py` modified +1/-1 (2 lines); hunks: -314,7 +314,7 @@ def _unified_attention_with_output_impl(; symbols: _unified_attention_with_output_impl
  - `python/sglang/srt/model_executor/model_runner.py` modified +0/-1 (1 lines); hunks: -193,7 +193,6
- Key code excerpts:

```diff
diff -- test/manual/models/test_granite_moe_hybrid.py
@@ -24,7 +24,7 @@ class TestGraniteMoeHybridExtraBuffer(
-        "--mamba-scheduler-strategy",
+        "--mamba-radix-cache-strategy",
diff -- python/sglang/srt/layers/moe/mega_moe.py
@@ -224,8 +224,8 @@ def _run_mega_routed(
-        f"{num_max_tokens_per_rank}; raise the env var or shrink "
-        f"cuda_graph_max_bs / chunked_prefill_size accordingly"
+        f"{num_max_tokens_per_rank}; raise the env var or lower "
+        f"--cuda-graph-max-bs-decode / --chunked-prefill-size accordingly"
diff -- python/sglang/srt/layers/communicator.py
@@ -1378,7 +1378,7 @@ def _gather_hidden_states_and_residual_moe(
-        # - CUDA graph warmup: not applicable when --disable-piecewise-cuda-graph is used.
+        # - CUDA graph warmup: not applicable when --cuda-graph-backend-prefill=disabled is used.
diff -- python/sglang/srt/layers/radix_attention.py
@@ -314,7 +314,7 @@ def _unified_attention_with_output_impl(
-    # they must appear in the schema when --enforce-piecewise-cuda-graph is on.
+    # they must appear in the schema when --cuda-graph-backend-prefill=tc_piecewise is on.
```

- Extracted files (not manually reviewed):
  - tests: `test/manual/models/test_granite_moe_hybrid.py` modified +1/-1
  - runtime: `python/sglang/srt/layers/moe/mega_moe.py` modified +2/-2; `python/sglang/srt/layers/communicator.py` modified +1/-1; `python/sglang/srt/layers/radix_attention.py` modified +1/-1; `python/sglang/srt/model_executor/model_runner.py` modified +0/-1; `python/sglang/srt/server_args.py` modified +34/-184; `python/sglang/srt/arg_groups/argparse_actions.py` modified +42/-11
- Risk and verification: The selected diff files include tests in `test/manual/models/test_granite_moe_hybrid.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #37679 - [GraniteMoE] Load split per-expert quantized MoE weights

- Link: https://github.com/sgl-project/sglang/pull/37679
- Status/date: merged / 2026-09-12
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granitemoe.py`, `test/registered/unit/models/test_granitemoe_split_expert_loading.py`; associated commits `ae1acf822dd3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +257/-0, 276 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_granitemoe_split_expert_loading.py` added +195/-0 (195 lines); hunks: -0,0 +1,195; symbols: _RecordingParam, __init__, weight_loader, _mapping, touching `_RecordingParam, __init__, weight_loader`; `python/sglang/srt/models/granitemoe.py` modified +62/-0 (62 lines); hunks: -54,6 +54,52 @@ def granitemoe_split_expert_weights(; -443,10 +489,26 @@ def forward(; symbols: granitemoe_split_expert_weights, _match_split_expert, _is_packed_expert, granitemoe_load_split_experts, touching `granitemoe_split_expert_weights, _match_split_expert, _is_packed_expert`.
- Code diff details:
  - `test/registered/unit/models/test_granitemoe_split_expert_loading.py` added +195/-0 (195 lines); hunks: -0,0 +1,195; symbols: _RecordingParam, __init__, weight_loader, _mapping
  - `python/sglang/srt/models/granitemoe.py` modified +62/-0 (62 lines); hunks: -54,6 +54,52 @@ def granitemoe_split_expert_weights(; -443,10 +489,26 @@ def forward(; symbols: granitemoe_split_expert_weights, _match_split_expert, _is_packed_expert, granitemoe_load_split_experts
- Key code excerpts:

```diff
diff -- test/registered/unit/models/test_granitemoe_split_expert_loading.py
@@ -0,0 +1,195 @@
+"""Unit tests for granitemoe_load_split_experts.
+Compressed-tensors checkpoints (llmcompressor) store MoE experts one tensor per
+expert per projection -- `experts.<id>.{gate,up,down}_proj.{weight,weight_scale}`
+-- while the unquantized HF checkpoint packs them into `input_linear` /
+`output_linear`. Only the packed layout was recognised, so every split expert
+tensor fell through to a `logger.warning(...not found in params_dict)` and was
diff -- python/sglang/srt/models/granitemoe.py
@@ -54,6 +54,52 @@ def granitemoe_split_expert_weights(
+def _match_split_expert(
+    name: str,
+    expert_params_mapping: list[tuple[str, str, int, str]],
+) -> Optional[tuple[str, int, str]]:
+    """Resolve a split-expert tensor name to (param_name, expert_id, shard_id)."""
+    for param_name, weight_name, expert_id, shard_id in expert_params_mapping:
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_granitemoe_split_expert_loading.py` added +195/-0
  - runtime: `python/sglang/srt/models/granitemoe.py` modified +62/-0
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_granitemoe_split_expert_loading.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #40068 - Read process groups through the runtime context

- Link: https://github.com/sgl-project/sglang/pull/40068
- Status/date: merged / 2026-09-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granitemoehybrid.py`; associated commits `afe71f4b9e9c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 165 files, +569/-608, 4904 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granitemoehybrid.py` modified +2/-3 (5 lines); hunks: -4,7 +4,6; -327,7 +326,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/granitemoehybrid.py` modified +2/-3 (5 lines); hunks: -4,7 +4,6; -327,7 +326,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granitemoehybrid.py
@@ -4,7 +4,6 @@
-from sglang.srt.distributed import get_pp_group
@@ -327,7 +326,7 @@ def __init__(
-        self.pp_group = get_pp_group()
+        self.pp_group = get_parallel().pp_group
@@ -443,7 +442,7 @@ def __init__(
-        self.pp_group = get_pp_group()
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granitemoehybrid.py` modified +2/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #40971 - [Refactor] Trim server configuration and runtime context comments

- Link: https://github.com/sgl-project/sglang/pull/40971
- Status/date: merged / 2026-09-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/model_overrides/granitemoehybrid.py`; associated commits `f766397f2eda`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 53 files, +256/-1199, 2483 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/arg_groups/model_overrides/granitemoehybrid.py` modified +1/-4 (5 lines); hunks: -1,7 +1,4.
- Code diff details:
  - `python/sglang/srt/arg_groups/model_overrides/granitemoehybrid.py` modified +1/-4 (5 lines); hunks: -1,7 +1,4
- Key code excerpts:

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/granitemoehybrid.py
@@ -1,7 +1,4 @@
-"""Config-time override declarations for granitemoehybrid.
-Architectures: GraniteMoeHybridForCausalLM.
-"""
+"""Config-time override declarations for granitemoehybrid."""
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/arg_groups/model_overrides/granitemoehybrid.py` modified +1/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/arg_groups/model_overrides/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #40638 - [Refactor] Read parallel placement in consumers

- Link: https://github.com/sgl-project/sglang/pull/40638
- Status/date: merged / 2026-09-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granitemoe.py`, `python/sglang/srt/models/granitemoehybrid.py`; associated commits `79fec592a8fd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 43 files, +242/-424, 1753 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granitemoehybrid.py` modified +0/-2 (2 lines); hunks: -66,7 +66,6 @@ def __init__(; -252,7 +251,6 @@ def __init__(; symbols: __init__, touching `__init__`; `python/sglang/srt/models/granitemoe.py` modified +0/-1 (1 lines); hunks: -117,7 +117,6 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/granitemoehybrid.py` modified +0/-2 (2 lines); hunks: -66,7 +66,6 @@ def __init__(; -252,7 +251,6 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/granitemoe.py` modified +0/-1 (1 lines); hunks: -117,7 +117,6 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granitemoehybrid.py
@@ -66,7 +66,6 @@ def __init__(
-                tp_size=get_parallel().tp_size,
@@ -252,7 +251,6 @@ def __init__(
-                tp_size=get_parallel().tp_size,
diff -- python/sglang/srt/models/granitemoe.py
@@ -117,7 +117,6 @@ def __init__(
-        tp_size: Optional[int] = None,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granitemoehybrid.py` modified +0/-2; `python/sglang/srt/models/granitemoe.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granitemoehybrid.py`, `python/sglang/srt/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #40980 - [Fix] MoE: require TopK layer_id to ensure routed expert captures

- Link: https://github.com/sgl-project/sglang/pull/40980
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granitemoe.py`; associated commits `3d4953839c39`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 23 files, +34/-2, 267 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granitemoe.py` modified +1/-0 (1 lines); hunks: -134,6 +134,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/granitemoe.py` modified +1/-0 (1 lines); hunks: -134,6 +134,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granitemoe.py
@@ -134,6 +134,7 @@ def __init__(
+            layer_id=layer_id,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granitemoe.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41816 - [Refactor] Add make_pp_layers so models stop handing their PP position down

- Link: https://github.com/sgl-project/sglang/pull/41816
- Status/date: merged / 2026-09-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granitemoehybrid.py`; associated commits `e7f6a9931363`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 50 files, +183/-192, 1334 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granitemoehybrid.py` modified +2/-4 (6 lines); hunks: -26,7 +26,7; -347,11 +347,9 @@ def get_layer(idx: int, prefix: str):; symbols: get_layer, touching `get_layer`.
- Code diff details:
  - `python/sglang/srt/models/granitemoehybrid.py` modified +2/-4 (6 lines); hunks: -26,7 +26,7; -347,11 +347,9 @@ def get_layer(idx: int, prefix: str):; symbols: get_layer
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granitemoehybrid.py
@@ -26,7 +26,7 @@
-from sglang.srt.utils import make_layers
+from sglang.srt.utils import make_pp_layers
@@ -347,11 +347,9 @@ def get_layer(idx: int, prefix: str):
-        self.layers, self.start_layer, self.end_layer = make_layers(
+        self.layers, self.start_layer, self.end_layer = make_pp_layers(
-            pp_rank=self.pp_group.rank_in_group,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granitemoehybrid.py` modified +2/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42306 - [Fix] Jet-Nemotron build and Granite MoE hybrid final norm

- Link: https://github.com/sgl-project/sglang/pull/42306
- Status/date: merged / 2026-10-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granitemoehybrid.py`; associated commits `2c739b225b41`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +20/-6, 90 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granitemoehybrid.py` modified +2/-2 (4 lines); hunks: -386,7 +386,7 @@ def forward(; -403,7 +403,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/granitemoehybrid.py` modified +2/-2 (4 lines); hunks: -386,7 +386,7 @@ def forward(; -403,7 +403,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granitemoehybrid.py
@@ -386,7 +386,7 @@ def forward(
-                aux_hidden_states.append(hidden_states + residual)
+                aux_hidden_states.append(hidden_states)
@@ -403,7 +403,7 @@ def forward(
-            hidden_states, _ = self.norm(hidden_states, residual)
+            hidden_states = self.norm(hidden_states)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granitemoehybrid.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42309 - [Refactor] Build the GLM-4, GLM-Image and Granite MoE hybrid decoders from stage boundaries

- Link: https://github.com/sgl-project/sglang/pull/42309
- Status/date: merged / 2026-10-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granitemoe.py`, `python/sglang/srt/models/granitemoehybrid.py`; associated commits `6faccf3e8448`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +314/-149, 839 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granitemoehybrid.py` modified +114/-65 (179 lines); hunks: -9,6 +9,15; -31,6 +40,35; symbols: _make_stages, GraniteMoeHybridMambaDecoderLayer, __init__, touching `_make_stages, GraniteMoeHybridMambaDecoderLayer, __init__`; `python/sglang/srt/models/granitemoe.py` modified +4/-1 (5 lines); hunks: -118,6 +118,7 @@ def __init__(; -145,7 +146,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/granitemoehybrid.py` modified +114/-65 (179 lines); hunks: -9,6 +9,15; -31,6 +40,35; symbols: _make_stages, GraniteMoeHybridMambaDecoderLayer, __init__
  - `python/sglang/srt/models/granitemoe.py` modified +4/-1 (5 lines); hunks: -118,6 +118,7 @@ def __init__(; -145,7 +146,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granitemoehybrid.py
@@ -9,6 +9,15 @@
+from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
+from sglang.srt.layers.layer_boundary import (
+    declare_attn,
+    declare_ffn,
+    make_stages,
+)
diff -- python/sglang/srt/models/granitemoe.py
@@ -118,6 +118,7 @@ def __init__(
+        reduce_results: bool = True,
@@ -145,7 +146,7 @@ def __init__(
-            reduce_results=True,
+            reduce_results=reduce_results,
@@ -166,6 +167,7 @@ def __init__(
+        reduce_results: bool = True,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granitemoehybrid.py` modified +114/-65; `python/sglang/srt/models/granitemoe.py` modified +4/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granitemoehybrid.py`, `python/sglang/srt/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42312 - [Refactor] Drop the reduction-skip mechanisms stage boundaries no longer use

- Link: https://github.com/sgl-project/sglang/pull/42312
- Status/date: merged / 2026-10-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granitemoehybrid.py`; associated commits `7be5e3473cdb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 73 files, +290/-429, 1678 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granitemoehybrid.py` modified +26/-28 (54 lines); hunks: -155,21 +155,20 @@ def forward(; -339,21 +338,20 @@ def forward(; symbols: forward, GraniteMoeHybridAttention, touching `forward, GraniteMoeHybridAttention`.
- Code diff details:
  - `python/sglang/srt/models/granitemoehybrid.py` modified +26/-28 (54 lines); hunks: -155,21 +155,20 @@ def forward(; -339,21 +338,20 @@ def forward(; symbols: forward, GraniteMoeHybridAttention
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granitemoehybrid.py
@@ -155,21 +155,20 @@ def forward(
-        with self.ffn_boundary.exit(forward_batch) as ffn_exit:
-            if self.shared_mlp is None:
-                if self.block_sparse_moe is not None:
-                    hidden_states = self.block_sparse_moe(hidden_states)
-                # else: skip
+        if self.shared_mlp is None:
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granitemoehybrid.py` modified +26/-28
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42481 - [Refactor] Build layer stacks in order with append_stages

- Link: https://github.com/sgl-project/sglang/pull/42481
- Status/date: merged / 2026-10-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granitemoehybrid.py`; associated commits `1f299e9f2f34`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 96 files, +1848/-1293, 5539 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granitemoehybrid.py` modified +5/-11 (16 lines); hunks: -11,9 +11,9; -40,13 +40,13; symbols: _make_stages, __init__, _scale_output, touching `_make_stages, __init__, _scale_output`.
- Code diff details:
  - `python/sglang/srt/models/granitemoehybrid.py` modified +5/-11 (16 lines); hunks: -11,9 +11,9; -40,13 +40,13; symbols: _make_stages, __init__, _scale_output
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granitemoehybrid.py
@@ -11,9 +11,9 @@
+    append_stages,
-    make_stages,
@@ -40,13 +40,13 @@
-def _make_stages(layer, config, layer_idx: int):
+def _make_stages(layer):
-    return make_stages(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granitemoehybrid.py` modified +5/-11
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42588 - [Refactor] Retain process groups in parallel linear layers

- Link: https://github.com/sgl-project/sglang/pull/42588
- Status/date: merged / 2026-10-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granite.py`; associated commits `64c7f65eaccc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 55 files, +1244/-738, 3897 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granite.py` modified +3/-1 (4 lines); hunks: -79,7 +79,9 @@ def build_attention_sinks(num_heads: int) -> nn.Parameter:; symbols: build_attention_sinks, touching `build_attention_sinks`.
- Code diff details:
  - `python/sglang/srt/models/granite.py` modified +3/-1 (4 lines); hunks: -79,7 +79,9 @@ def build_attention_sinks(num_heads: int) -> nn.Parameter:; symbols: build_attention_sinks
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granite.py
@@ -79,7 +79,9 @@ def build_attention_sinks(num_heads: int) -> nn.Parameter:
-    set_weight_attrs(sinks, {"weight_loader": sharded_weight_loader(0)})
+    set_weight_attrs(
+        sinks, {"weight_loader": sharded_weight_loader(0, parallel_group="tp")}
+    )
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granite.py` modified +3/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #43460 - [Refactor] Declare every model's stages from a shared function and drop the meta-device neighbour build

- Link: https://github.com/sgl-project/sglang/pull/43460
- Status/date: merged / 2026-10-10
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granitemoehybrid.py`; associated commits `234ccba7f625`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 65 files, +1404/-1072, 4300 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granitemoehybrid.py` modified +33/-23 (56 lines); hunks: -1,3 +1,4; -40,29 +41,37; symbols: _make_stages, _has_moe, stage_facts, GraniteMoeHybridMambaDecoderLayer, touching `_make_stages, _has_moe, stage_facts`.
- Code diff details:
  - `python/sglang/srt/models/granitemoehybrid.py` modified +33/-23 (56 lines); hunks: -1,3 +1,4; -40,29 +41,37; symbols: _make_stages, _has_moe, stage_facts, GraniteMoeHybridMambaDecoderLayer
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granitemoehybrid.py
@@ -1,3 +1,4 @@
+from functools import partial
@@ -40,29 +41,37 @@
-def _make_stages(layer):
-    """Both kinds of layer scale their mixer and FFN outputs by
-    residual_multiplier, add them in the activation dtype and normalize the sum
-    as a separate step."""
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granitemoehybrid.py` modified +33/-23
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #43688 - [Fix] Adapt to transformers 5.18 / 5.19 changes

- Link: https://github.com/sgl-project/sglang/pull/43688
- Status/date: merged / 2026-10-12
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/configs/granitemoehybrid.py`; associated commits `166b4ae7fcd7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +39/-58, 181 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/configs/granitemoehybrid.py` modified +1/-2 (3 lines); hunks: -272,8 +272,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/configs/granitemoehybrid.py` modified +1/-2 (3 lines); hunks: -272,8 +272,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/configs/granitemoehybrid.py
@@ -272,8 +272,7 @@ def __init__(
-        # HF's `PreTrainedConfig.validate_layer_type` rewrites layer_types to
-        # transformers >= 5.15 schema, so map them back afterwards.
+        # `PreTrainedConfig` rewrites legacy layer_types on init, so map them back.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/configs/granitemoehybrid.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/configs/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #44993 - [Refactor] moe: Derive layer contracts from the selected quant method

- Link: https://github.com/sgl-project/sglang/pull/44993
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granitemoe.py`; associated commits `4f8f06faf3ac`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 95 files, +2599/-372, 4583 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granitemoe.py` modified +1/-0 (1 lines); hunks: -150,6 +150,7 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `python/sglang/srt/models/granitemoe.py` modified +1/-0 (1 lines); hunks: -150,6 +150,7 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granitemoe.py
@@ -150,6 +150,7 @@ def __init__(
+        self.topk.bind_runner_backend(self.experts.runner_backend)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granitemoe.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #46481 - [Chore] ci: Update test est_time values

- Link: https://github.com/sgl-project/sglang/pull/46481
- Status/date: merged / 2026-10-26
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/unit/models/test_granitemoe_split_expert_loading.py`; associated commits `fb40bdcff3b5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1142 files, +1170/-1170, 10330 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_granitemoe_split_expert_loading.py` modified +1/-1 (2 lines); hunks: -11,7 +11,7.
- Code diff details:
  - `test/registered/unit/models/test_granitemoe_split_expert_loading.py` modified +1/-1 (2 lines); hunks: -11,7 +11,7
- Key code excerpts:

```diff
diff -- test/registered/unit/models/test_granitemoe_split_expert_loading.py
@@ -11,7 +11,7 @@
-register_cpu_ci(est_time=6, suite="base-a-test-cpu")
+register_cpu_ci(est_time=10, suite="base-a-test-cpu")
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_granitemoe_split_expert_loading.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_granitemoe_split_expert_loading.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #41289 - [Fix] compressed-tensors: Serve split-expert MXFP4 MoE via FP4 Marlin

- Link: https://github.com/sgl-project/sglang/pull/41289
- Status/date: merged / 2026-10-28
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granitemoe.py`; associated commits `bb4bb0138172`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +784/-62, 1224 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granitemoe.py` modified +4/-0 (4 lines); hunks: -148,6 +148,10 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/granitemoe.py` modified +4/-0 (4 lines); hunks: -148,6 +148,10 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granitemoe.py
@@ -148,6 +148,10 @@ def __init__(
+            # granitemoe_load_split_experts maps llmcompressor's per-expert
+            # tensors onto the `_packed` param names, which Mxfp4MoEMethod
+            # does not register.
+            serves_fused_mxfp4=False,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granitemoe.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48781 - [Refactor] utils: Split `common.py` into topic modules and owner packages

- Link: https://github.com/sgl-project/sglang/pull/48781
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoe.py`, `python/sglang/srt/models/granitemoehybrid.py`; associated commits `6b13469f91d6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 586 files, +6036/-5598, 13352 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granite.py` modified +1/-1 (2 lines); hunks: -38,6 +38,7; -48,7 +49,6; `python/sglang/srt/models/granitemoe.py` modified +1/-1 (2 lines); hunks: -21,6 +21,7; -30,7 +31,6; `python/sglang/srt/models/granitemoehybrid.py` modified +1/-1 (2 lines); hunks: -27,6 +27,7; -36,7 +37,6.
- Code diff details:
  - `python/sglang/srt/models/granite.py` modified +1/-1 (2 lines); hunks: -38,6 +38,7; -48,7 +49,6
  - `python/sglang/srt/models/granitemoe.py` modified +1/-1 (2 lines); hunks: -21,6 +21,7; -30,7 +31,6
  - `python/sglang/srt/models/granitemoehybrid.py` modified +1/-1 (2 lines); hunks: -27,6 +27,7; -36,7 +37,6
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granite.py
@@ -38,6 +38,7 @@
+from sglang.srt.layers.utils.common import add_prefix, set_weight_attrs
@@ -48,7 +49,6 @@
-from sglang.srt.utils import add_prefix, set_weight_attrs
diff -- python/sglang/srt/models/granitemoe.py
@@ -21,6 +21,7 @@
+from sglang.srt.layers.utils.common import add_prefix
@@ -30,7 +31,6 @@
-from sglang.srt.utils import add_prefix
diff -- python/sglang/srt/models/granitemoehybrid.py
@@ -27,6 +27,7 @@
+from sglang.srt.layers.utils.layer_list import make_pp_layers
@@ -36,7 +37,6 @@
-from sglang.srt.utils import make_pp_layers
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granite.py` modified +1/-1; `python/sglang/srt/models/granitemoe.py` modified +1/-1; `python/sglang/srt/models/granitemoehybrid.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoe.py`, `python/sglang/srt/models/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48827 - [Refactor] utils: Keep sglang.srt and sglang.kernels off sglang.utils

- Link: https://github.com/sgl-project/sglang/pull/48827
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granite.py`; associated commits `44da79bf1ecc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 72 files, +363/-290, 1762 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granite.py` modified +2/-2 (4 lines); hunks: -20,6 +20,7; -49,7 +50,6; symbols: get_weights_by_name, touching `get_weights_by_name`.
- Code diff details:
  - `python/sglang/srt/models/granite.py` modified +2/-2 (4 lines); hunks: -20,6 +20,7; -49,7 +50,6; symbols: get_weights_by_name
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granite.py
@@ -20,6 +20,7 @@
+import traceback
@@ -49,7 +50,6 @@
-from sglang.utils import get_exception_traceback
@@ -542,7 +542,7 @@ def get_weights_by_name(
-                f"Error getting weights by name {name} in GraniteForCausalLM: {get_exception_traceback()}"
+                f"Error getting weights by name {name} in GraniteForCausalLM: {traceback.format_exc()}"
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granite.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #49600 - [Feat] function_call: Add granite_toolcall_parser for Granite 4.2

- Link: https://github.com/sgl-project/sglang/pull/49600
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx`, `python/sglang/srt/function_call/granite_toolcall_detector.py`, `test/registered/unit/function_call/test_granite_toolcall_detector.py`; associated commits `0745bfe49b85`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +738/-37, 907 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/function_call/granite_toolcall_detector.py` added +416/-0 (416 lines); hunks: -0,0 +1,416; symbols: GraniteToolCallDetector, __init__, has_tool_call, _lookup_param_schema, touching `GraniteToolCallDetector, __init__, has_tool_call`; `test/registered/unit/function_call/test_granite_toolcall_detector.py` added +195/-0 (195 lines); hunks: -0,0 +1,195; symbols: _call, _assemble, TestGraniteToolCallDetector, setUp, touching `_call, _assemble, TestGraniteToolCallDetector`; `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` modified +2/-2 (4 lines); hunks: -100,7 +100,7 @@ import { Playground } from "/src/snippets/_playground.jsx";; -174,7 +174,7 @@ Answer:.
- Code diff details:
  - `python/sglang/srt/function_call/granite_toolcall_detector.py` added +416/-0 (416 lines); hunks: -0,0 +1,416; symbols: GraniteToolCallDetector, __init__, has_tool_call, _lookup_param_schema
  - `test/registered/unit/function_call/test_granite_toolcall_detector.py` added +195/-0 (195 lines); hunks: -0,0 +1,195; symbols: _call, _assemble, TestGraniteToolCallDetector, setUp
  - `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` modified +2/-2 (4 lines); hunks: -100,7 +100,7 @@ import { Playground } from "/src/snippets/_playground.jsx";; -174,7 +174,7 @@ Answer:
- Key code excerpts:

```diff
diff -- python/sglang/srt/function_call/granite_toolcall_detector.py
@@ -0,0 +1,416 @@
+"""Tool-call detector for Granite 4.2 (``--tool-call-parser granite_toolcall_parser``).
+Granite 4.2 emits tool calls in an XML layout::
+    <tool_call>
+    <function=func_name>
+    <parameter=key>value</parameter>
+    </function>
diff -- test/registered/unit/function_call/test_granite_toolcall_detector.py
@@ -0,0 +1,195 @@
+"""Unit tests for GraniteToolCallDetector — no server, no model loading."""
+import json
+import random
+from sglang.srt.entrypoints.openai.protocol import Function, Tool
+from sglang.srt.function_call.function_call_parser import FunctionCallParser
+from sglang.srt.function_call.granite_toolcall_detector import GraniteToolCallDetector
diff -- docs/cookbook/autoregressive/IBM/Granite-4.2.mdx
@@ -100,7 +100,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/function_call/granite_toolcall_detector.py` added +416/-0
  - tests: `test/registered/unit/function_call/test_granite_toolcall_detector.py` added +195/-0
  - docs: `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` modified +2/-2
- Risk and verification: The selected diff files include tests in `test/registered/unit/function_call/test_granite_toolcall_detector.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #45898 - [Fix] granitemoe: Declare packed_modules_mapping so per-projection quant targets match qkv_proj

- Link: https://github.com/sgl-project/sglang/pull/45898
- Status/date: merged / 2026-11-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granitemoe.py`; associated commits `6f5e302243c8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +9/-0, 16 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granitemoe.py` modified +9/-0 (9 lines); hunks: -439,6 +439,15 @@ def forward(; symbols: forward, GraniteMoeForCausalLM, touching `forward, GraniteMoeForCausalLM`.
- Code diff details:
  - `python/sglang/srt/models/granitemoe.py` modified +9/-0 (9 lines); hunks: -439,6 +439,15 @@ def forward(; symbols: forward, GraniteMoeForCausalLM
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granitemoe.py
@@ -439,6 +439,15 @@ def forward(
+    # The fused linears and the checkpoint modules they load from. A quant config
+    # that targets q_proj/k_proj/v_proj separately (e.g. compressed-tensors with
+    # its own scheme for attention) can only be matched to qkv_proj through this.
+    # input_linear is GraniteMoeShared's shared-expert gate+up, stored fused.
+    packed_modules_mapping = {
+        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granitemoe.py` modified +9/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granitemoe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50106 - [Feat] cli: Export Cookbook commands for every config-driven LLM/VLM page

- Link: https://github.com/sgl-project/sglang/pull/50106
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/cli/_commands/ibm-granite--granite-4.2-30b.json`, `python/sglang/cli/_commands/ibm-granite--granite-4.2-3b.json`, `python/sglang/cli/_commands/ibm-granite--granite-4.2-8b.json`; associated commits `b1970bc473cf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 139 files, +1357/-137, 1738 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/cli/_commands/ibm-granite--granite-4.2-30b.json` added +4/-0 (4 lines); hunks: -0,0 +1,4; `python/sglang/cli/_commands/ibm-granite--granite-4.2-3b.json` added +4/-0 (4 lines); hunks: -0,0 +1,4; `python/sglang/cli/_commands/ibm-granite--granite-4.2-8b.json` added +4/-0 (4 lines); hunks: -0,0 +1,4.
- Code diff details:
  - `python/sglang/cli/_commands/ibm-granite--granite-4.2-30b.json` added +4/-0 (4 lines); hunks: -0,0 +1,4
  - `python/sglang/cli/_commands/ibm-granite--granite-4.2-3b.json` added +4/-0 (4 lines); hunks: -0,0 +1,4
  - `python/sglang/cli/_commands/ibm-granite--granite-4.2-8b.json` added +4/-0 (4 lines); hunks: -0,0 +1,4
- Key code excerpts:

```diff
diff -- python/sglang/cli/_commands/ibm-granite--granite-4.2-30b.json
@@ -0,0 +1,4 @@
+[
+  {"hw":"h200","mode":"balanced","verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/IBM/Granite-4.2#hw=h200&variant=30b&quant=bf16&strat
+  {"hw":"b200","mode":"balanced","verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/IBM/Granite-4.2#hw=b200&variant=30b&quant=bf16&strat
+]
diff -- python/sglang/cli/_commands/ibm-granite--granite-4.2-3b.json
@@ -0,0 +1,4 @@
+[
+  {"hw":"h200","mode":"balanced","verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/IBM/Granite-4.2#hw=h200&variant=3b&quant=bf16&strate
+  {"hw":"b200","mode":"balanced","verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/IBM/Granite-4.2#hw=b200&variant=3b&quant=bf16&strate
+]
diff -- python/sglang/cli/_commands/ibm-granite--granite-4.2-8b.json
@@ -0,0 +1,4 @@
+[
+  {"hw":"h200","mode":"balanced","verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/IBM/Granite-4.2#hw=h200&variant=8b&quant=bf16&strate
+  {"hw":"b200","mode":"balanced","verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/IBM/Granite-4.2#hw=b200&variant=8b&quant=bf16&strate
+]
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/cli/_commands/ibm-granite--granite-4.2-30b.json` added +4/-0; `python/sglang/cli/_commands/ibm-granite--granite-4.2-3b.json` added +4/-0; `python/sglang/cli/_commands/ibm-granite--granite-4.2-8b.json` added +4/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/cli/_commands/ibm-granite--granite-4.2-30b.json`, `python/sglang/cli/_commands/ibm-granite--granite-4.2-3b.json`, `python/sglang/cli/_commands/ibm-granite--granite-4.2-8b.json`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50804 - [Refactor] models: Fix silent failures and prune dead code in srt models and layers (2/4)

- Link: https://github.com/sgl-project/sglang/pull/50804
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/configs/granitemoehybrid.py`, `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoehybrid.py`; associated commits `b1ef3a60797a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 311 files, +3324/-5988, 15825 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/granitemoehybrid.py` modified +15/-40 (55 lines); hunks: -24,6 +24,9; -38,7 +41,11; symbols: _has_moe, __init__, GraniteMoeHybridForCausalLM, _load_expert, touching `_has_moe, __init__, GraniteMoeHybridForCausalLM`; `python/sglang/srt/models/granite.py` modified +0/-13 (13 lines); hunks: -408,19 +408,6 @@ def forward(; symbols: forward, get_module_name_from_weight_name, get_num_params, load_weights, touching `forward, get_module_name_from_weight_name, get_num_params`; `python/sglang/srt/configs/granitemoehybrid.py` modified +0/-3 (3 lines); hunks: -15,13 +15,10.
- Code diff details:
  - `python/sglang/srt/models/granitemoehybrid.py` modified +15/-40 (55 lines); hunks: -24,6 +24,9; -38,7 +41,11; symbols: _has_moe, __init__, GraniteMoeHybridForCausalLM, _load_expert
  - `python/sglang/srt/models/granite.py` modified +0/-13 (13 lines); hunks: -408,19 +408,6 @@ def forward(; symbols: forward, get_module_name_from_weight_name, get_num_params, load_weights
  - `python/sglang/srt/configs/granitemoehybrid.py` modified +0/-3 (3 lines); hunks: -15,13 +15,10
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/granitemoehybrid.py
@@ -24,6 +24,9 @@
+from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
+    CompressedTensorsConfig,
+)
@@ -38,7 +41,11 @@
-from .granitemoe import GraniteMoeMoE, GraniteMoeSharedMLP
+from .granitemoe import (
diff -- python/sglang/srt/models/granite.py
@@ -408,19 +408,6 @@ def forward(
-    def get_module_name_from_weight_name(self, name):
-        for param_name, weight_name, shard_id, num_shard in self.stacked_params_mapping:
-            if weight_name in name:
-                return (
-                    name.replace(weight_name, param_name)[: -len(".weight")],
-                    num_shard,
diff -- python/sglang/srt/configs/granitemoehybrid.py
@@ -15,13 +15,10 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/granitemoehybrid.py` modified +15/-40; `python/sglang/srt/models/granite.py` modified +0/-13; `python/sglang/srt/configs/granitemoehybrid.py` modified +0/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/granitemoehybrid.py`, `python/sglang/srt/models/granite.py`, `python/sglang/srt/configs/granitemoehybrid.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50798 - [Doc] [Intel] cookbook: add validated Xeon recipes for 21 autoregressive models

- Link: https://github.com/sgl-project/sglang/pull/50798
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`; associated commits `80dc25fdc0b3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +375/-22, 777 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +57/-1 (58 lines); hunks: -3,7 +3,11 @@ export const config = {; -63,7 +67,9 @@ export const config = {.
- Code diff details:
  - `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +57/-1 (58 lines); hunks: -3,7 +3,11 @@ export const config = {; -63,7 +67,9 @@ export const config = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/ibm-granite/granite-4.2.jsx
@@ -3,7 +3,11 @@ export const config = {
-  supportedHardware: ["h200", "b200"],
+  supportedHardware: ["h200", "b200", "xeon"],
+  hardware: [
+    { id: "xeon", label: "XEON", vram: "CPU", vendor: "cpu" },
+  ],
+  runModes: (base) => base.hw === "xeon" ? ["python"] : ["python", "docker"],
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +57/-1
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #47370 - [Doc] [XPU] Cookbook: Update to the cookbook for models supported by Intel Arc Pro B-Series GPUs

- Link: https://github.com/sgl-project/sglang/pull/47370
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`; associated commits `f0df902bf48b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 22 files, +340/-50, 866 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +29/-3 (32 lines); hunks: -3,11 +3,12 @@ export const config = {; -112,6 +113,31 @@ export const config = {.
- Code diff details:
  - `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +29/-3 (32 lines); hunks: -3,11 +3,12 @@ export const config = {; -112,6 +113,31 @@ export const config = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/ibm-granite/granite-4.2.jsx
@@ -3,11 +3,12 @@ export const config = {
-  supportedHardware: ["h200", "b200", "xeon"],
+  supportedHardware: ["h200", "b200", "xeon", "arc_b"],
-    { id: "xeon", label: "XEON", vram: "CPU", vendor: "cpu" },
+    { id: "xeon", label: "XEON", vram: "CPU", vendor: "intel" },
+    { id: "arc_b", label: "BMG", vram: "GPU", vendor: "intel" },
-  runModes: (base) => base.hw === "xeon" ? ["python"] : ["python", "docker"],
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +29/-3
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #54271 - [Doc] cookbook: Browse models by modality and use case from page tags

- Link: https://github.com/sgl-project/sglang/pull/54271
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx`; associated commits `ae39f65932c2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 210 files, +1404/-215, 3140 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7.
- Code diff details:
  - `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/IBM/Granite-4.2.mdx
@@ -2,6 +2,7 @@
+modalities: [text]
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` modified +1/-0
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #53957 - [Chore] ci: Update test est_time values

- Link: https://github.com/sgl-project/sglang/pull/53957
- Status/date: merged / 2026-12-05
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/unit/function_call/test_granite_toolcall_detector.py`, `test/registered/unit/models/test_granitemoe_split_expert_loading.py`; associated commits `22a8bda2c80b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1259 files, +1284/-1284, 11371 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/function_call/test_granite_toolcall_detector.py` modified +1/-1 (2 lines); hunks: -10,7 +10,7; symbols: _call, touching `_call`; `test/registered/unit/models/test_granitemoe_split_expert_loading.py` modified +1/-1 (2 lines); hunks: -11,7 +11,7.
- Code diff details:
  - `test/registered/unit/function_call/test_granite_toolcall_detector.py` modified +1/-1 (2 lines); hunks: -10,7 +10,7; symbols: _call
  - `test/registered/unit/models/test_granitemoe_split_expert_loading.py` modified +1/-1 (2 lines); hunks: -11,7 +11,7
- Key code excerpts:

```diff
diff -- test/registered/unit/function_call/test_granite_toolcall_detector.py
@@ -10,7 +10,7 @@
-register_cpu_ci(1.0, "base-a-test-cpu")
+register_cpu_ci(2, "base-a-test-cpu")
diff -- test/registered/unit/models/test_granitemoe_split_expert_loading.py
@@ -11,7 +11,7 @@
-register_cpu_ci(est_time=10, suite="base-a-test-cpu")
+register_cpu_ci(est_time=8, suite="base-a-test-cpu")
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/function_call/test_granite_toolcall_detector.py` modified +1/-1; `test/registered/unit/models/test_granitemoe_split_expert_loading.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/registered/unit/function_call/test_granite_toolcall_detector.py`, `test/registered/unit/models/test_granitemoe_split_expert_loading.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #56084 - [Refactor] model_loader: Move WeightsMapper and AutoWeightsLoader out of models/utils.py

- Status/date: merged / 2026-12-07T22:50:30Z

Weight-name mapping and automatic loading were imported from the models package by loaders and model implementations. Their common home is now model_loader.auto_loader; the changed checkpoint classes import the shared implementation there. Check importability and a load with remapped names. This refactor alone establishes no change in serving speed.

`from sglang.srt.model_loader.auto_loader import WeightsMapper` · [Changed source: `python/sglang/srt/layers/quantization/base_config.py`](https://github.com/sgl-project/sglang/blob/ff9b508f36b3d6ab5a26ec63e902e2a2389325a5/python/sglang/srt/layers/quantization/base_config.py) · [Full patch, 1,231 lines, 42 files, +290/−286](https://github.com/sgl-project/sglang/pull/56084/files)

### PR #54980 - [Doc] [Intel] cookbook: add validated Xeon recipes for 10 autoregressive and VLA models

- Link: https://github.com/sgl-project/sglang/pull/54980
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`; associated commits `f35b8b9cd24d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +181/-26, 421 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +0/-1 (1 lines); hunks: -68,7 +68,6 @@ export const config = {.
- Code diff details:
  - `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +0/-1 (1 lines); hunks: -68,7 +68,6 @@ export const config = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/ibm-granite/granite-4.2.jsx
@@ -68,7 +68,6 @@ export const config = {
-    normalizeDeltas: (deltas, derived, base) => base.hw === "xeon" ? {} : deltas,
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +0/-1
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #57391 - [Refactor] benchmark: Rename the three entries and remove `offline_throughput`

- Link: https://github.com/sgl-project/sglang/pull/57391
- Status/date: merged / 2026-12-12
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`; associated commits `c1e8dcc57aa1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 352 files, +8440/-8966, 17764 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +1/-1 (2 lines); hunks: -44,7 +44,7 @@ export const config = {; `python/sglang/srt/models/torch_native_llama.py` modified +2/-2 (4 lines); hunks: -30,10 +30,10; `python/sglang/srt/models/zaya.py` modified +1/-1 (2 lines); hunks: -497,7 +497,7 @@ def __init__(; symbols: __init__, touching `__init__`; `python/sglang/benchmark/serving.py` modified +13/-2915 (2928 lines).
- Code diff details:
  - `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +1/-1 (2 lines); hunks: -44,7 +44,7 @@ export const config = {
  - `python/sglang/srt/models/torch_native_llama.py` modified +2/-2 (4 lines); hunks: -30,10 +30,10
  - `python/sglang/srt/models/zaya.py` modified +1/-1 (2 lines); hunks: -497,7 +497,7 @@ def __init__(; symbols: __init__
  - `python/sglang/benchmark/serving.py` modified +13/-2915 (2928 lines)
  - `python/sglang/benchmark/server_traffic.py` added +2923/-0 (2923 lines)
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/ibm-granite/granite-4.2.jsx
@@ -44,7 +44,7 @@ export const config = {
-`python -m sglang.benchmark.serving \\
+`python -m sglang.benchmark.server_traffic \\
diff -- python/sglang/srt/models/torch_native_llama.py
@@ -30,10 +30,10 @@
-An end-to-end example can be found in `python/sglang/benchmark/one_batch.py`.
+An end-to-end example can be found in `python/sglang/benchmark/model_batch.py`.
-$ python3 -m sglang.benchmark.one_batch --correct \
+$ python3 -m sglang.benchmark.model_batch --correct \
diff -- python/sglang/srt/models/zaya.py
@@ -497,7 +497,7 @@ def __init__(
-        # (1.6-2.25x slower than ReplicatedLinear in bench_one_batch), so the
+        # (1.6-2.25x slower than ReplicatedLinear in model_batch), so the
diff -- python/sglang/benchmark/one_batch_server.py
@@ -1,1845 +1,21 @@
-"""
-Benchmark the latency of running a single batch with a server.
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +1/-1
  - runtime: `python/sglang/srt/models/torch_native_llama.py` modified +2/-2; `python/sglang/srt/models/zaya.py` modified +1/-1; `python/sglang/benchmark/serving.py` modified +13/-2915; `python/sglang/benchmark/server_traffic.py` added +2923/-0; `python/sglang/benchmark/one_batch_server.py` modified +15/-1839; `python/sglang/benchmark/server_batch.py` added +1845/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/torch_native_llama.py`, `python/sglang/srt/models/zaya.py`, `python/sglang/benchmark/serving.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #57938 - [Doc] cookbook: Link recipe and directory tags to matching models

- Link: https://github.com/sgl-project/sglang/pull/57938
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx`; associated commits `3babbdb3af84`
- Generated inventory (not a manual audit): GitHub files API, 198 files, +956/-577, 3352 patch lines available.

- `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` modified +3/-0 (3 lines); hunks: -3,8 +3,11 @@ title: Granite 4.2

```diff
diff -- docs/cookbook/autoregressive/IBM/Granite-4.2.mdx
@@ -3,8 +3,11 @@ title: Granite 4.2
+capabilities: [reasoning, tool-calling]
+<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=reasoning">Reasoning</a><a href="/cookbook
```

### PR #51581 - [Perf] moe: Load fused expert tensors in one copy

- Link: https://github.com/sgl-project/sglang/pull/51581
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granitemoe.py`, `test/registered/unit/models/test_granitemoe_split_expert_loading.py`; associated commits `025d7e90dd3f`
- Generated inventory (not a manual audit): GitHub files API, 10 files, +567/-130, 963 patch lines available.

- `test/registered/unit/models/test_granitemoe_split_expert_loading.py` modified +37/-28 (65 lines); hunks: -19,7 +19,7; -153,18 +153,6 @@ def test_non_expert_tensors_pass_through_untouched(self):; symbols: test_non_expert_tensors_pass_through_untouched, test_packed_layout_experts_pass_through, test_unrecognised_expert_tensor_raises, TestIsPackedExpert
- `python/sglang/srt/models/granitemoe.py` modified +24/-22 (46 lines); hunks: -35,23 +35,29; -67,11 +73,6 @@ def _match_split_expert(; symbols: granitemoe_split_expert_weights, granitemoe_load_packed_experts, _match_split_expert, _is_packed_expert

```diff
diff -- test/registered/unit/models/test_granitemoe_split_expert_loading.py
@@ -19,7 +19,7 @@
-    _is_packed_expert,
+    granitemoe_load_packed_experts,
@@ -153,18 +153,6 @@ def test_non_expert_tensors_pass_through_untouched(self):
-    def test_packed_layout_experts_pass_through(self):
-        """The packed (unquantized) path pre-splits into w1/w2/w3, which load
-        downstream. Claiming or rejecting them here breaks the bf16 model."""
diff -- python/sglang/srt/models/granitemoe.py
@@ -35,23 +35,29 @@
-def granitemoe_split_expert_weights(
+def granitemoe_load_packed_experts(
+    params_dict: dict[str, torch.nn.Parameter],
-    """Split the packed expert tensors into per-expert w1/w2/w3."""
+    """Load the packed expert tensors, yielding the tensors it does not claim."""
-            for e in range(weight.size(0)):
```

### PR #56777 - [Doc] [Intel] cookbook: Add Intel Arc B-Series (BMG) configs for IFM Jais-3, K2-Horizon, and IBM Granite-4.2

- Link: https://github.com/sgl-project/sglang/pull/56777
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`; associated commits `0b364f07b9ef`
- Generated inventory (not a manual audit): GitHub files API, 3 files, +114/-17, 274 patch lines available.

- `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +25/-5 (30 lines); hunks: -69,7 +69,7 @@ export const config = {; -81,7 +81,7 @@ export const config = {

```diff
diff -- docs/src/snippets/configs/ibm-granite/granite-4.2.jsx
@@ -69,7 +69,7 @@ export const config = {
-      showWhen: (base) => base.hw !== "xeon",
+      showWhen: (base) => base.hw !== "xeon" && base.hw !== "arc_b",
@@ -81,7 +81,7 @@ export const config = {
-      showWhen: (base) => base.hw !== "xeon",
+      showWhen: (base) => base.hw !== "xeon" && base.hw !== "arc_b",
@@ -94,7 +94,7 @@ export const config = {
```

### PR #58989 - [Doc] cookbook: Deprecate legacy pickers, polish HIG layout, and clean website copy

- Link: https://github.com/sgl-project/sglang/pull/58989
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`; associated commits `6db9b2958649`
- Generated inventory (not a manual audit): GitHub files API, 268 files, +17824/-17086, 38126 patch lines available.

- `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +2/-2 (4 lines); hunks: -89,7 +89,7 @@ export const config = {; -100,7 +100,7 @@ export const config = {

```diff
diff -- docs/src/snippets/configs/ibm-granite/granite-4.2.jsx
@@ -89,7 +89,7 @@ export const config = {
-        { id: "nixl", label: "NiXL" },
+        { id: "nixl", label: "NIXL" },
@@ -100,7 +100,7 @@ export const config = {
-        { id: "nixl", label: "NiXL" },
+        { id: "nixl", label: "NIXL" },
```

### PR #54341 - [Test] [NPU] granite-4.2: Add NPU manual test and weight path

- Link: https://github.com/sgl-project/sglang/pull/54341
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `test/manual/ascend/llm_models/test_npu_granite_4_2_3b.py`; associated commits `fbffa4487bef`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +32/-0, 40 patch lines available.

- `test/manual/ascend/llm_models/test_npu_granite_4_2_3b.py` added +29/-0 (29 lines); hunks: -0,0 +1,29; symbols: TestGranite42_3B

```diff
diff -- test/manual/ascend/llm_models/test_npu_granite_4_2_3b.py
@@ -0,0 +1,29 @@
+import unittest
+from sglang.test.ascend.gsm8k_ascend_mixin import GSM8KAscendMixin
+from sglang.test.ascend.test_ascend_utils import GRANITE_4_2_3B_WEIGHTS_PATH
+from sglang.test.test_utils import CustomTestCase
+class TestGranite42_3B(GSM8KAscendMixin, CustomTestCase):
+    """Testcase: Verify that the inference accuracy of the ibm-granite/granite-4.2-3b model on the GSM8K dataset is no less than 0.72.
```

### PR #58324 - [Doc] docker: Point docs at the per-family lmsysorg Docker Hub repos

- Link: https://github.com/sgl-project/sglang/pull/58324
- Status/date: merged / 2026-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx`, `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`; associated commits `7ee124b5277c`
- Generated inventory (not a manual audit): GitHub files API, 57 files, +158/-136, 846 patch lines available.

- `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +2/-2 (4 lines); hunks: -59,8 +59,8 @@ export const config = {
- `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` modified +3/-3 (6 lines); hunks: -33,7 +33,7 @@ Then run the **Python** output of the command panel below in t...; -53,7 +53,7 @@ import { benchmarks } from "/src/snippets/configs/ibm-granite/...
- `python/sglang/srt/mem_cache/storage/flexkv/README.md` modified +3/-3 (6 lines); hunks: -16,7 +16,7 @@ exercised. Adjust paths / model / GPU as needed.; -32,7 +32,7 @@ docker run -d --name flexkv-sglang \

```diff
diff -- docs/src/snippets/configs/ibm-granite/granite-4.2.jsx
@@ -59,8 +59,8 @@ export const config = {
-    h200: "lmsysorg/sglang:dev",
-    b200: "lmsysorg/sglang:dev",
+    h200: "lmsysorg/sglang-nightly:dev",
+    b200: "lmsysorg/sglang-nightly:dev",
diff -- docs/cookbook/autoregressive/IBM/Granite-4.2.mdx
@@ -33,7 +33,7 @@ Then run the **Python** output of the command panel below in that environment.
-docker pull lmsysorg/sglang:dev
+docker pull lmsysorg/sglang-nightly:dev
@@ -53,7 +53,7 @@ import { benchmarks } from "/src/snippets/configs/ibm-granite/granite-4.2-benchm
-  The H200 speed results use `lmsysorg/sglang:dev` at SGLang commit `d59c1ddf7` and the B200 results at commit `d10a656ad8`; the launch recipes were verified end to end on both GP
+  The H200 speed results use `lmsysorg/sglang-nightly:dev` at SGLang commit `d59c1ddf7` and the B200 results at commit `d10a656ad8`; the launch recipes were verified end to end on
@@ -106,7 +106,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
diff -- python/sglang/srt/mem_cache/storage/flexkv/README.md
@@ -16,7 +16,7 @@ exercised. Adjust paths / model / GPU as needed.
-* `lmsysorg/sglang:dev` (or any sglang container with CUDA 12.x + torch 2.10+).
+* `lmsysorg/sglang-nightly:dev` (or any sglang container with CUDA 12.x + torch 2.10+).
```

### PR #59086 - [Refactor] kernels: Share SM120 MLA dispatch and speculative verification setup

- Link: https://github.com/sgl-project/sglang/pull/59086
- Status/date: merged / 2026-12-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoe.py`, `python/sglang/srt/models/granitemoehybrid.py`; associated commits `38aa6c343b0e`
- Generated inventory (not a manual audit): GitHub files API, 331 files, +7634/-15000, 36306 patch lines available.

- `python/sglang/srt/models/granitemoehybrid.py` modified +40/-58 (98 lines); hunks: -79,6 +79,44 @@ def _make_stages(layer, config: GraniteMoeHybridConfig, layer...; -106,35 +144,7 @@ def __init__(; symbols: _make_stages, _init_decoder_ffn, GraniteMoeHybridMambaDecoderLayer, __init__
- `python/sglang/srt/models/granite.py` modified +3/-14 (17 lines); hunks: -30,9 +30,9; -95,19 +95,8 @@ def __init__(; symbols: __init__
- `python/sglang/srt/models/granitemoe.py` modified +2/-14 (16 lines); hunks: -19,7 +19,7; -224,19 +224,7 @@ def __init__(; symbols: __init__

```diff
diff -- python/sglang/srt/models/granitemoehybrid.py
@@ -79,6 +79,44 @@ def _make_stages(layer, config: GraniteMoeHybridConfig, layer_idx: int):
+def _init_decoder_ffn(
+    layer: nn.Module,
+    config: GraniteMoeHybridConfig,
+    layer_idx: int,
+    quant_config: QuantizationConfig | None,
+    prefix: str,
diff -- python/sglang/srt/models/granite.py
@@ -30,9 +30,9 @@
-    MergedColumnParallelLinear,
+    init_gated_mlp_projections,
@@ -95,19 +95,8 @@ def __init__(
-        self.gate_up_proj = MergedColumnParallelLinear(
-            hidden_size,
-            [intermediate_size] * 2,
diff -- python/sglang/srt/models/granitemoe.py
@@ -19,7 +19,7 @@
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
