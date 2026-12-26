# SGLang IBM Granite 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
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

## PR 覆盖总览

- Git 时间线核对至 [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3)（2026-12-26）
- git 追溯 PR 数: 61
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 61
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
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

## 逐 PR diff 审计卡

### PR #2437 - Add support for IBM Granite 3.x models

- 链接: https://github.com/sgl-project/sglang/pull/2437
- 状态/时间: merged / 2024-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granite.py`；关联提交 `993956c6b1e4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+562/-1，可读 patch 615 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granite.py` added +517/-0 (517 lines); hunks: -0,0 +1,517; symbols: GraniteMLP, __init__, forward, GraniteAttention，涉及 `GraniteMLP, __init__, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granite.py` added +517/-0 (517 lines); hunks: -0,0 +1,517; symbols: GraniteMLP, __init__, forward, GraniteAttention
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granite.py` added +517/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granite.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2907 - feat: remove vllm distributed

- 链接: https://github.com/sgl-project/sglang/pull/2907
- 状态/时间: merged / 2025-01-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granite.py`；关联提交 `5dc54f1a627a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 45 个文件，+111/-102，可读 patch 713 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granite.py` modified +1/-1 (2 lines); hunks: -22,9 +22,9。
- 代码 diff 细节:
  - `python/sglang/srt/models/granite.py` modified +1/-1 (2 lines); hunks: -22,9 +22,9
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/granite.py
@@ -22,9 +22,9 @@
-from vllm.distributed import get_tensor_model_parallel_world_size
+from sglang.srt.distributed import get_tensor_model_parallel_world_size
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granite.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granite.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2964 - feat: remove vllm get_rope

- 链接: https://github.com/sgl-project/sglang/pull/2964
- 状态/时间: merged / 2025-01-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granite.py`；关联提交 `2add697d7a5f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 30 个文件，+1026/-217，可读 patch 1739 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granite.py` modified +1/-1 (2 lines); hunks: -22,7 +22,6; -36,6 +35,7。
- 代码 diff 细节:
  - `python/sglang/srt/models/granite.py` modified +1/-1 (2 lines); hunks: -22,7 +22,6; -36,6 +35,7
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/granite.py
@@ -22,7 +22,6 @@
-from vllm.model_executor.layers.rotary_embedding import get_rope
@@ -36,6 +35,7 @@
+from sglang.srt.layers.rotary_embedding import get_rope
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granite.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granite.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #3790 - [QUANT] Add GPTQModel Dynamic Quantization + `lm_head` Quantization

- 链接: https://github.com/sgl-project/sglang/pull/3790
- 状态/时间: merged / 2025-03-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granite.py`；关联提交 `56a724eba301`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 56 个文件，+1988/-282，可读 patch 6516 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granite.py` modified +21/-9 (30 lines); hunks: -42,6 +42,7; -62,14 +63,14 @@ def __init__(; symbols: __init__, forward，涉及 `__init__, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granite.py` modified +21/-9 (30 lines); hunks: -42,6 +42,7; -62,14 +63,14 @@ def __init__(; symbols: __init__, forward
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granite.py` modified +21/-9
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granite.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #4686 - Fix loading KV quantization scale; Enable modelopt kv cache

- 链接: https://github.com/sgl-project/sglang/pull/4686
- 状态/时间: merged / 2025-04-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granite.py`；关联提交 `2695ab053754`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 38 个文件，+153/-78，可读 patch 692 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granite.py` modified +1/-0 (1 lines); hunks: -158,6 +158,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granite.py` modified +1/-0 (1 lines); hunks: -158,6 +158,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/granite.py
@@ -158,6 +158,7 @@ def __init__(
+            quant_config=quant_config,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granite.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granite.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #7959 - Feat: Support Granite 3.0 MoE in SGLang

- 链接: https://github.com/sgl-project/sglang/pull/7959
- 状态/时间: merged / 2025-07-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granitemoe.py`；关联提交 `8a3235570403`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+381/-0，可读 patch 386 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granitemoe.py` added +379/-0 (379 lines); hunks: -0,0 +1,379; symbols: GraniteMoeMoE, __init__, forward, GraniteMoeAttention，涉及 `GraniteMoeMoE, __init__, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granitemoe.py` added +379/-0 (379 lines); hunks: -0,0 +1,379; symbols: GraniteMoeMoE, __init__, forward, GraniteMoeAttention
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granitemoe.py` added +379/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granitemoe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #7966 - [1/N] MoE Refactor: refactor `select_experts`

- 链接: https://github.com/sgl-project/sglang/pull/7966
- 状态/时间: merged / 2025-07-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granitemoe.py`；关联提交 `15ad6c908670`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 39 个文件，+557/-872，可读 patch 2848 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granitemoe.py` modified +8/-2 (10 lines); hunks: -15,6 +15,7; -60,14 +61,18 @@ def __init__(; symbols: __init__, forward，涉及 `__init__, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granitemoe.py` modified +8/-2 (10 lines); hunks: -15,6 +15,7; -60,14 +61,18 @@ def __init__(; symbols: __init__, forward
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granitemoe.py` modified +8/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granitemoe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #8448 - Support EPLB in FusedMoE

- 链接: https://github.com/sgl-project/sglang/pull/8448
- 状态/时间: merged / 2025-07-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granitemoe.py`；关联提交 `9effeb5bddf2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 15 个文件，+107/-11，可读 patch 407 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granitemoe.py` modified +3/-0 (3 lines); hunks: -43,6 +43,7 @@ def __init__(; -71,6 +72,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granitemoe.py` modified +3/-0 (3 lines); hunks: -43,6 +43,7 @@ def __init__(; -71,6 +72,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/granitemoe.py
@@ -43,6 +43,7 @@ def __init__(
+        layer_id: int,
@@ -71,6 +72,7 @@ def __init__(
+            layer_id=layer_id,
@@ -203,6 +205,7 @@ def __init__(
+            layer_id=layer_id,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granitemoe.py` modified +3/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granitemoe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #8987 - Fix incorrect default get_hidden_dim logic

- 链接: https://github.com/sgl-project/sglang/pull/8987
- 状态/时间: merged / 2025-08-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granite.py`；关联提交 `6e2151183b69`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+36/-143，可读 patch 236 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granite.py` modified +0/-25 (25 lines); hunks: -363,31 +363,6 @@ def forward(; symbols: forward, get_hidden_dim, get_module_name, get_module_name_from_weight_name，涉及 `forward, get_hidden_dim, get_module_name`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granite.py` modified +0/-25 (25 lines); hunks: -363,31 +363,6 @@ def forward(; symbols: forward, get_hidden_dim, get_module_name, get_module_name_from_weight_name
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granite.py` modified +0/-25
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granite.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #8849 - [6/N] MoE Refactor: Cleanup MoE-related configs

- 链接: https://github.com/sgl-project/sglang/pull/8849
- 状态/时间: merged / 2025-08-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granitemoe.py`；关联提交 `295895120df4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 69 个文件，+958/-1039，可读 patch 4640 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granitemoe.py` modified +0/-1 (1 lines); hunks: -76,7 +76,6 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granitemoe.py` modified +0/-1 (1 lines); hunks: -76,7 +76,6 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/granitemoe.py
@@ -76,7 +76,6 @@ def __init__(
-            tp_size=tp_size,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granitemoe.py` modified +0/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granitemoe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #18040 - Model: Support IBM Granite (Dense/Mamba + MoE)

- 链接: https://github.com/sgl-project/sglang/pull/18040
- 状态/时间: merged / 2026-02-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/granitemoehybrid.py`, `python/sglang/srt/models/granitemoehybrid.py`；关联提交 `1ce3420784c2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+1072/-0，可读 patch 1134 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granitemoehybrid.py` added +737/-0 (737 lines); hunks: -0,0 +1,737; symbols: GraniteMoeSharedMLP, __init__, forward, GraniteMoeHybridMambaDecoderLayer，涉及 `GraniteMoeSharedMLP, __init__, forward`；`python/sglang/srt/configs/granitemoehybrid.py` added +301/-0 (301 lines); hunks: -0,0 +1,301; symbols: GraniteMoeHybridConfig, to, __init__, mamba_layer_ids，涉及 `GraniteMoeHybridConfig, to, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granitemoehybrid.py` added +737/-0 (737 lines); hunks: -0,0 +1,737; symbols: GraniteMoeSharedMLP, __init__, forward, GraniteMoeHybridMambaDecoderLayer
  - `python/sglang/srt/configs/granitemoehybrid.py` added +301/-0 (301 lines); hunks: -0,0 +1,301; symbols: GraniteMoeHybridConfig, to, __init__, mamba_layer_ids
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granitemoehybrid.py` added +737/-0; `python/sglang/srt/configs/granitemoehybrid.py` added +301/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granitemoehybrid.py`, `python/sglang/srt/configs/granitemoehybrid.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #17784 - Upgrade transformers==5.3.0

- 链接: https://github.com/sgl-project/sglang/pull/17784
- 状态/时间: merged / 2026-03-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoe.py`；关联提交 `d1e95af28206`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 95 个文件，+1136/-343，可读 patch 2752 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granite.py` modified +2/-2 (4 lines); hunks: -187,8 +187,8 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/srt/models/granitemoe.py` modified +1/-1 (2 lines); hunks: -187,7 +187,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granite.py` modified +2/-2 (4 lines); hunks: -187,8 +187,8 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/granitemoe.py` modified +1/-1 (2 lines); hunks: -187,7 +187,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granite.py` modified +2/-2; `python/sglang/srt/models/granitemoe.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #25182 - chore: add vLLM SPDX copyright headers to ported files

- 链接: https://github.com/sgl-project/sglang/pull/25182
- 状态/时间: merged / 2026-05-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granite.py`；关联提交 `0a2615df24a2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 136 个文件，+255/-0，可读 patch 872 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granite.py` modified +3/-0 (3 lines); hunks: -1,3 +1,6。
- 代码 diff 细节:
  - `python/sglang/srt/models/granite.py` modified +3/-0 (3 lines); hunks: -1,3 +1,6
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/granite.py
@@ -1,3 +1,6 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granite.py` modified +3/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granite.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #25983 - feat(model_runner): remove pool/backend refs from ForwardBatch via ForwardContext

- 链接: https://github.com/sgl-project/sglang/pull/25983
- 状态/时间: merged / 2026-05-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granitemoehybrid.py`；关联提交 `c5251a98a9d4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 77 个文件，+1227/-905，可读 patch 5236 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granitemoehybrid.py` modified +2/-1 (3 lines); hunks: -29,6 +29,7; -139,7 +140,7 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granitemoehybrid.py` modified +2/-1 (3 lines); hunks: -29,6 +29,7; -139,7 +140,7 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/granitemoehybrid.py
@@ -29,6 +29,7 @@
+from sglang.srt.model_executor.forward_context import get_attn_backend
@@ -139,7 +140,7 @@ def forward(
-        attn_backend = forward_batch.attn_backend
+        attn_backend = get_attn_backend()
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granitemoehybrid.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granitemoehybrid.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #15829 - [feat] Support `extra_buffer` in Mamba2-based models

- 链接: https://github.com/sgl-project/sglang/pull/15829
- 状态/时间: merged / 2026-05-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granitemoehybrid.py`, `test/manual/models/test_granite_moe_hybrid.py`；关联提交 `e958f4561f93`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 17 个文件，+405/-130，可读 patch 965 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/manual/models/test_granite_moe_hybrid.py` added +33/-0 (33 lines); hunks: -0,0 +1,33; symbols: TestGraniteMoeHybrid, TestGraniteMoeHybridExtraBuffer，涉及 `TestGraniteMoeHybrid, TestGraniteMoeHybridExtraBuffer`；`python/sglang/srt/models/granitemoehybrid.py` modified +1/-0 (1 lines); hunks: -148,6 +148,7 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `test/manual/models/test_granite_moe_hybrid.py` added +33/-0 (33 lines); hunks: -0,0 +1,33; symbols: TestGraniteMoeHybrid, TestGraniteMoeHybridExtraBuffer
  - `python/sglang/srt/models/granitemoehybrid.py` modified +1/-0 (1 lines); hunks: -148,6 +148,7 @@ def forward(; symbols: forward
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `test/manual/models/test_granite_moe_hybrid.py` added +33/-0
  - runtime: `python/sglang/srt/models/granitemoehybrid.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/manual/models/test_granite_moe_hybrid.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #28567 - Add get_parallel(): a structured accessor for parallel-topology state

- 链接: https://github.com/sgl-project/sglang/pull/28567
- 状态/时间: merged / 2026-06-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoe.py`, `python/sglang/srt/models/granitemoehybrid.py`；关联提交 `53318911cab4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 184 个文件，+1865/-1727，可读 patch 8932 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granitemoehybrid.py` modified +5/-4 (9 lines); hunks: -5,7 +5,7; -32,6 +32,7; symbols: __init__，涉及 `__init__`；`python/sglang/srt/models/granite.py` modified +2/-2 (4 lines); hunks: -26,7 +26,6; -45,6 +44,7; symbols: __init__，涉及 `__init__`；`python/sglang/srt/models/granitemoe.py` modified +2/-2 (4 lines); hunks: -6,7 +6,6; -26,6 +25,7; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granitemoehybrid.py` modified +5/-4 (9 lines); hunks: -5,7 +5,7; -32,6 +32,7; symbols: __init__
  - `python/sglang/srt/models/granite.py` modified +2/-2 (4 lines); hunks: -26,7 +26,6; -45,6 +44,7; symbols: __init__
  - `python/sglang/srt/models/granitemoe.py` modified +2/-2 (4 lines); hunks: -6,7 +6,6; -26,6 +25,7; symbols: __init__
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granitemoehybrid.py` modified +5/-4; `python/sglang/srt/models/granite.py` modified +2/-2; `python/sglang/srt/models/granitemoe.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granitemoehybrid.py`, `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #30492 - [refactor] Adopt get_parallel() everywhere and close out the parallel wrapper surface

- 链接: https://github.com/sgl-project/sglang/pull/30492
- 状态/时间: merged / 2026-07-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/granitemoehybrid.py`；关联提交 `e703f9e566a6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 71 个文件，+341/-415，可读 patch 2483 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/configs/granitemoehybrid.py` modified +2/-2 (4 lines); hunks: -18,6 +18,7; -287,10 +288,9 @@ def full_attention_layer_ids(self):; symbols: full_attention_layer_ids, mamba2_cache_params，涉及 `full_attention_layer_ids, mamba2_cache_params`。
- 代码 diff 细节:
  - `python/sglang/srt/configs/granitemoehybrid.py` modified +2/-2 (4 lines); hunks: -18,6 +18,7; -287,10 +288,9 @@ def full_attention_layer_ids(self):; symbols: full_attention_layer_ids, mamba2_cache_params
- 关键代码摘录:

```diff
diff -- python/sglang/srt/configs/granitemoehybrid.py
@@ -18,6 +18,7 @@
+from sglang.srt.runtime_context import get_parallel
@@ -287,10 +288,9 @@ def full_attention_layer_ids(self):
-        from sglang.srt.layers.dp_attention import get_attention_tp_size
-            tp_world_size=get_attention_tp_size(),
+            tp_world_size=get_parallel().attn_tp_size,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/configs/granitemoehybrid.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/configs/granitemoehybrid.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #32611 - Fix transcription & audio-understanding for ASR/audio/speech models

- 链接: https://github.com/sgl-project/sglang/pull/32611
- 状态/时间: merged / 2026-08-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/entrypoints/openai/transcription_adapters/granite_speech.py`；关联提交 `3e5ce26c2dab`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+610/-16，可读 patch 730 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/entrypoints/openai/transcription_adapters/granite_speech.py` added +63/-0 (63 lines); hunks: -0,0 +1,63; symbols: GraniteSpeechAdapter, build_sampling_params, build_verbose_response，涉及 `GraniteSpeechAdapter, build_sampling_params, build_verbose_response`。
- 代码 diff 细节:
  - `python/sglang/srt/entrypoints/openai/transcription_adapters/granite_speech.py` added +63/-0 (63 lines); hunks: -0,0 +1,63; symbols: GraniteSpeechAdapter, build_sampling_params, build_verbose_response
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/entrypoints/openai/transcription_adapters/granite_speech.py` added +63/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/entrypoints/openai/transcription_adapters/granite_speech.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #35794 - Add SGLang Granite SWA support via existing Granite models

- 链接: https://github.com/sgl-project/sglang/pull/35794
- 状态/时间: merged / 2026-08-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/granitemoehybrid.py`, `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoe.py`, `python/sglang/srt/models/granitemoehybrid.py`；关联提交 `70983bd7dbd5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+232/-124，可读 patch 622 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granitemoe.py` modified +134/-51 (185 lines); hunks: -1,13 +1,15; -25,9 +27,32; symbols: granitemoe_split_expert_weights, GraniteMoeMoE, forward, GraniteMoeSharedMLP，涉及 `granitemoe_split_expert_weights, GraniteMoeMoE, forward`；`python/sglang/srt/models/granite.py` modified +61/-17 (78 lines); hunks: -24,7 +24,7; -43,13 +43,44; symbols: granite_layer_attn_params, build_attention_sinks, GraniteMLP, __init__，涉及 `granite_layer_attn_params, build_attention_sinks, GraniteMLP`；`python/sglang/srt/models/granitemoehybrid.py` modified +2/-48 (50 lines); hunks: -2,22 +2,16; -35,47 +29,7; symbols: GraniteMoeSharedMLP, __init__, forward, GraniteMoeHybridMambaDecoderLayer，涉及 `GraniteMoeSharedMLP, __init__, forward`；`python/sglang/srt/configs/granitemoehybrid.py` modified +11/-1 (12 lines); hunks: -26,6 +26,12; -186,7 +192,7 @@ def __init__(; symbols: _to_sglang_layer_types, GraniteMoeHybridConfig, to, __init__，涉及 `_to_sglang_layer_types, GraniteMoeHybridConfig, to`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granitemoe.py` modified +134/-51 (185 lines); hunks: -1,13 +1,15; -25,9 +27,32; symbols: granitemoe_split_expert_weights, GraniteMoeMoE, forward, GraniteMoeSharedMLP
  - `python/sglang/srt/models/granite.py` modified +61/-17 (78 lines); hunks: -24,7 +24,7; -43,13 +43,44; symbols: granite_layer_attn_params, build_attention_sinks, GraniteMLP, __init__
  - `python/sglang/srt/models/granitemoehybrid.py` modified +2/-48 (50 lines); hunks: -2,22 +2,16; -35,47 +29,7; symbols: GraniteMoeSharedMLP, __init__, forward, GraniteMoeHybridMambaDecoderLayer
  - `python/sglang/srt/configs/granitemoehybrid.py` modified +11/-1 (12 lines); hunks: -26,6 +26,12; -186,7 +192,7 @@ def __init__(; symbols: _to_sglang_layer_types, GraniteMoeHybridConfig, to, __init__
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granitemoe.py` modified +134/-51; `python/sglang/srt/models/granite.py` modified +61/-17; `python/sglang/srt/models/granitemoehybrid.py` modified +2/-48; `python/sglang/srt/configs/granitemoehybrid.py` modified +11/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granitemoe.py`, `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoehybrid.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #35921 - [Fix] Read the granite sinks dtype from the exec bag, not the legacy global shim

- 链接: https://github.com/sgl-project/sglang/pull/35921
- 状态/时间: merged / 2026-08-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granite.py`；关联提交 `0ee3749e07a8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+5/-4，可读 patch 23 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granite.py` modified +5/-4 (9 lines); hunks: -47,8 +47,7; -74,8 +73,10 @@ def granite_layer_attn_params(; symbols: granite_layer_attn_params, build_attention_sinks，涉及 `granite_layer_attn_params, build_attention_sinks`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granite.py` modified +5/-4 (9 lines); hunks: -47,8 +47,7; -74,8 +73,10 @@ def granite_layer_attn_params(; symbols: granite_layer_attn_params, build_attention_sinks
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granite.py` modified +5/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granite.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #36286 - docs(cookbook): add IBM Granite 4.2 cookbook

- 链接: https://github.com/sgl-project/sglang/pull/36286
- 状态/时间: merged / 2026-08-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx`, `docs/src/snippets/configs/ibm-granite/granite-4.2-benchmarks.jsx`, `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`；关联提交 `b760f7fb1949`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+545/-0，可读 patch 562 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` added +192/-0 (192 lines); hunks: -0,0 +1,192；`docs/src/snippets/configs/ibm-granite/granite-4.2-benchmarks.jsx` added +110/-0 (110 lines); hunks: -0,0 +1,110；`docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` added +231/-0 (231 lines); hunks: -0,0 +1,231。
- 代码 diff 细节:
  - `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` added +192/-0 (192 lines); hunks: -0,0 +1,192
  - `docs/src/snippets/configs/ibm-granite/granite-4.2-benchmarks.jsx` added +110/-0 (110 lines); hunks: -0,0 +1,110
  - `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` added +231/-0 (231 lines); hunks: -0,0 +1,231
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` added +192/-0; `docs/src/snippets/configs/ibm-granite/granite-4.2-benchmarks.jsx` added +110/-0; `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` added +231/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`, `docs/src/snippets/configs/ibm-granite/granite-4.2-benchmarks.jsx`, `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #36342 - docs(cookbook): use auto parser resolution for Granite 4.2

- 链接: https://github.com/sgl-project/sglang/pull/36342
- 状态/时间: merged / 2026-08-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx`, `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`；关联提交 `99c02d71b170`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+16/-16，可读 patch 88 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +14/-14 (28 lines); hunks: -70,8 +70,8 @@ export const config = {; -112,8 +112,8 @@ export const config = {；`docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` modified +2/-2 (4 lines); hunks: -99,8 +99,8 @@ import { Playground } from "/src/snippets/_playground.jsx";。
- 代码 diff 细节:
  - `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +14/-14 (28 lines); hunks: -70,8 +70,8 @@ export const config = {; -112,8 +112,8 @@ export const config = {
  - `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` modified +2/-2 (4 lines); hunks: -99,8 +99,8 @@ import { Playground } from "/src/snippets/_playground.jsx";
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +14/-14; `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` modified +2/-2
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`, `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #37087 - [Config] Round 5.2: the per-model declarations get their own modules

- 链接: https://github.com/sgl-project/sglang/pull/37087
- 状态/时间: merged / 2026-08-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/granitemoehybrid.py`；关联提交 `e51a3ae65e34`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 44 个文件，+2898/-1730，可读 patch 5205 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/model_overrides/granitemoehybrid.py` added +23/-0 (23 lines); hunks: -0,0 +1,23; symbols: _granite_moe_hybrid_overrides，涉及 `_granite_moe_hybrid_overrides`。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/model_overrides/granitemoehybrid.py` added +23/-0 (23 lines); hunks: -0,0 +1,23; symbols: _granite_moe_hybrid_overrides
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/model_overrides/granitemoehybrid.py` added +23/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/model_overrides/granitemoehybrid.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #37210 - [CI][RFC] Replace black-jupyter with ruff-format

- 链接: https://github.com/sgl-project/sglang/pull/37210
- 状态/时间: merged / 2026-09-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoe.py`, `python/sglang/srt/models/granitemoehybrid.py`；关联提交 `28262c20df6f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1411 个文件，+7767/-8177，可读 patch 38144 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granitemoe.py` modified +0/-5 (5 lines); hunks: -115,7 +115,6 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; -155,7 +154,6 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; symbols: forward, GraniteMoeSharedMLP, __init__, GraniteMoeAttention，涉及 `forward, GraniteMoeSharedMLP, __init__`；`python/sglang/srt/models/granite.py` modified +1/-2 (3 lines); hunks: -109,8 +109,7 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/srt/models/granitemoehybrid.py` modified +0/-1 (1 lines); hunks: -179,7 +179,6 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granitemoe.py` modified +0/-5 (5 lines); hunks: -115,7 +115,6 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; -155,7 +154,6 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; symbols: forward, GraniteMoeSharedMLP, __init__, GraniteMoeAttention
  - `python/sglang/srt/models/granite.py` modified +1/-2 (3 lines); hunks: -109,8 +109,7 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/granitemoehybrid.py` modified +0/-1 (1 lines); hunks: -179,7 +179,6 @@ def __init__(; symbols: __init__
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granitemoe.py` modified +0/-5; `python/sglang/srt/models/granite.py` modified +1/-2; `python/sglang/srt/models/granitemoehybrid.py` modified +0/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granitemoe.py`, `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoehybrid.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #38375 - [Config] Retire get_global_server_args, and clear the deprecated flags that have a replacement

- 链接: https://github.com/sgl-project/sglang/pull/38375
- 状态/时间: merged / 2026-09-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/manual/models/test_granite_moe_hybrid.py`；关联提交 `db272201a2db`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 213 个文件，+626/-893，可读 patch 4500 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/manual/models/test_granite_moe_hybrid.py` modified +1/-1 (2 lines); hunks: -24,7 +24,7 @@ class TestGraniteMoeHybridExtraBuffer(; symbols: TestGraniteMoeHybridExtraBuffer，涉及 `TestGraniteMoeHybridExtraBuffer`；`python/sglang/srt/layers/moe/mega_moe.py` modified +2/-2 (4 lines); hunks: -224,8 +224,8 @@ def _run_mega_routed(; symbols: _run_mega_routed，涉及 `_run_mega_routed`；`python/sglang/srt/layers/communicator.py` modified +1/-1 (2 lines); hunks: -1378,7 +1378,7 @@ def _gather_hidden_states_and_residual_moe(; symbols: _gather_hidden_states_and_residual_moe，涉及 `_gather_hidden_states_and_residual_moe`；`python/sglang/srt/layers/radix_attention.py` modified +1/-1 (2 lines); hunks: -314,7 +314,7 @@ def _unified_attention_with_output_impl(; symbols: _unified_attention_with_output_impl，涉及 `_unified_attention_with_output_impl`。
- 代码 diff 细节:
  - `test/manual/models/test_granite_moe_hybrid.py` modified +1/-1 (2 lines); hunks: -24,7 +24,7 @@ class TestGraniteMoeHybridExtraBuffer(; symbols: TestGraniteMoeHybridExtraBuffer
  - `python/sglang/srt/layers/moe/mega_moe.py` modified +2/-2 (4 lines); hunks: -224,8 +224,8 @@ def _run_mega_routed(; symbols: _run_mega_routed
  - `python/sglang/srt/layers/communicator.py` modified +1/-1 (2 lines); hunks: -1378,7 +1378,7 @@ def _gather_hidden_states_and_residual_moe(; symbols: _gather_hidden_states_and_residual_moe
  - `python/sglang/srt/layers/radix_attention.py` modified +1/-1 (2 lines); hunks: -314,7 +314,7 @@ def _unified_attention_with_output_impl(; symbols: _unified_attention_with_output_impl
  - `python/sglang/srt/model_executor/model_runner.py` modified +0/-1 (1 lines); hunks: -193,7 +193,6
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `test/manual/models/test_granite_moe_hybrid.py` modified +1/-1
  - runtime: `python/sglang/srt/layers/moe/mega_moe.py` modified +2/-2; `python/sglang/srt/layers/communicator.py` modified +1/-1; `python/sglang/srt/layers/radix_attention.py` modified +1/-1; `python/sglang/srt/model_executor/model_runner.py` modified +0/-1; `python/sglang/srt/server_args.py` modified +34/-184; `python/sglang/srt/arg_groups/argparse_actions.py` modified +42/-11
- 验证与风险: 选中的变更文件包含测试 `test/manual/models/test_granite_moe_hybrid.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #37679 - [GraniteMoE] Load split per-expert quantized MoE weights

- 链接: https://github.com/sgl-project/sglang/pull/37679
- 状态/时间: merged / 2026-09-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granitemoe.py`, `test/registered/unit/models/test_granitemoe_split_expert_loading.py`；关联提交 `ae1acf822dd3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+257/-0，可读 patch 276 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_granitemoe_split_expert_loading.py` added +195/-0 (195 lines); hunks: -0,0 +1,195; symbols: _RecordingParam, __init__, weight_loader, _mapping，涉及 `_RecordingParam, __init__, weight_loader`；`python/sglang/srt/models/granitemoe.py` modified +62/-0 (62 lines); hunks: -54,6 +54,52 @@ def granitemoe_split_expert_weights(; -443,10 +489,26 @@ def forward(; symbols: granitemoe_split_expert_weights, _match_split_expert, _is_packed_expert, granitemoe_load_split_experts，涉及 `granitemoe_split_expert_weights, _match_split_expert, _is_packed_expert`。
- 代码 diff 细节:
  - `test/registered/unit/models/test_granitemoe_split_expert_loading.py` added +195/-0 (195 lines); hunks: -0,0 +1,195; symbols: _RecordingParam, __init__, weight_loader, _mapping
  - `python/sglang/srt/models/granitemoe.py` modified +62/-0 (62 lines); hunks: -54,6 +54,52 @@ def granitemoe_split_expert_weights(; -443,10 +489,26 @@ def forward(; symbols: granitemoe_split_expert_weights, _match_split_expert, _is_packed_expert, granitemoe_load_split_experts
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_granitemoe_split_expert_loading.py` added +195/-0
  - runtime: `python/sglang/srt/models/granitemoe.py` modified +62/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_granitemoe_split_expert_loading.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #40068 - Read process groups through the runtime context

- 链接: https://github.com/sgl-project/sglang/pull/40068
- 状态/时间: merged / 2026-09-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granitemoehybrid.py`；关联提交 `afe71f4b9e9c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 165 个文件，+569/-608，可读 patch 4904 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granitemoehybrid.py` modified +2/-3 (5 lines); hunks: -4,7 +4,6; -327,7 +326,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granitemoehybrid.py` modified +2/-3 (5 lines); hunks: -4,7 +4,6; -327,7 +326,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granitemoehybrid.py` modified +2/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granitemoehybrid.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #40971 - [Refactor] Trim server configuration and runtime context comments

- 链接: https://github.com/sgl-project/sglang/pull/40971
- 状态/时间: merged / 2026-09-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/granitemoehybrid.py`；关联提交 `f766397f2eda`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 53 个文件，+256/-1199，可读 patch 2483 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/model_overrides/granitemoehybrid.py` modified +1/-4 (5 lines); hunks: -1,7 +1,4。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/model_overrides/granitemoehybrid.py` modified +1/-4 (5 lines); hunks: -1,7 +1,4
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/granitemoehybrid.py
@@ -1,7 +1,4 @@
-"""Config-time override declarations for granitemoehybrid.
-Architectures: GraniteMoeHybridForCausalLM.
-"""
+"""Config-time override declarations for granitemoehybrid."""
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/model_overrides/granitemoehybrid.py` modified +1/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/model_overrides/granitemoehybrid.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #40638 - [Refactor] Read parallel placement in consumers

- 链接: https://github.com/sgl-project/sglang/pull/40638
- 状态/时间: merged / 2026-09-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granitemoe.py`, `python/sglang/srt/models/granitemoehybrid.py`；关联提交 `79fec592a8fd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 43 个文件，+242/-424，可读 patch 1753 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granitemoehybrid.py` modified +0/-2 (2 lines); hunks: -66,7 +66,6 @@ def __init__(; -252,7 +251,6 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/srt/models/granitemoe.py` modified +0/-1 (1 lines); hunks: -117,7 +117,6 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granitemoehybrid.py` modified +0/-2 (2 lines); hunks: -66,7 +66,6 @@ def __init__(; -252,7 +251,6 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/granitemoe.py` modified +0/-1 (1 lines); hunks: -117,7 +117,6 @@ def __init__(; symbols: __init__
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granitemoehybrid.py` modified +0/-2; `python/sglang/srt/models/granitemoe.py` modified +0/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granitemoehybrid.py`, `python/sglang/srt/models/granitemoe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #40980 - [Fix] MoE: require TopK layer_id to ensure routed expert captures

- 链接: https://github.com/sgl-project/sglang/pull/40980
- 状态/时间: merged / 2026-09-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granitemoe.py`；关联提交 `3d4953839c39`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 23 个文件，+34/-2，可读 patch 267 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granitemoe.py` modified +1/-0 (1 lines); hunks: -134,6 +134,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granitemoe.py` modified +1/-0 (1 lines); hunks: -134,6 +134,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/granitemoe.py
@@ -134,6 +134,7 @@ def __init__(
+            layer_id=layer_id,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granitemoe.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granitemoe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41816 - [Refactor] Add make_pp_layers so models stop handing their PP position down

- 链接: https://github.com/sgl-project/sglang/pull/41816
- 状态/时间: merged / 2026-09-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granitemoehybrid.py`；关联提交 `e7f6a9931363`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 50 个文件，+183/-192，可读 patch 1334 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granitemoehybrid.py` modified +2/-4 (6 lines); hunks: -26,7 +26,7; -347,11 +347,9 @@ def get_layer(idx: int, prefix: str):; symbols: get_layer，涉及 `get_layer`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granitemoehybrid.py` modified +2/-4 (6 lines); hunks: -26,7 +26,7; -347,11 +347,9 @@ def get_layer(idx: int, prefix: str):; symbols: get_layer
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granitemoehybrid.py` modified +2/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granitemoehybrid.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42306 - [Fix] Jet-Nemotron build and Granite MoE hybrid final norm

- 链接: https://github.com/sgl-project/sglang/pull/42306
- 状态/时间: merged / 2026-10-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granitemoehybrid.py`；关联提交 `2c739b225b41`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+20/-6，可读 patch 90 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granitemoehybrid.py` modified +2/-2 (4 lines); hunks: -386,7 +386,7 @@ def forward(; -403,7 +403,7 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granitemoehybrid.py` modified +2/-2 (4 lines); hunks: -386,7 +386,7 @@ def forward(; -403,7 +403,7 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/granitemoehybrid.py
@@ -386,7 +386,7 @@ def forward(
-                aux_hidden_states.append(hidden_states + residual)
+                aux_hidden_states.append(hidden_states)
@@ -403,7 +403,7 @@ def forward(
-            hidden_states, _ = self.norm(hidden_states, residual)
+            hidden_states = self.norm(hidden_states)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granitemoehybrid.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granitemoehybrid.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42309 - [Refactor] Build the GLM-4, GLM-Image and Granite MoE hybrid decoders from stage boundaries

- 链接: https://github.com/sgl-project/sglang/pull/42309
- 状态/时间: merged / 2026-10-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granitemoe.py`, `python/sglang/srt/models/granitemoehybrid.py`；关联提交 `6faccf3e8448`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+314/-149，可读 patch 839 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granitemoehybrid.py` modified +114/-65 (179 lines); hunks: -9,6 +9,15; -31,6 +40,35; symbols: _make_stages, GraniteMoeHybridMambaDecoderLayer, __init__，涉及 `_make_stages, GraniteMoeHybridMambaDecoderLayer, __init__`；`python/sglang/srt/models/granitemoe.py` modified +4/-1 (5 lines); hunks: -118,6 +118,7 @@ def __init__(; -145,7 +146,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granitemoehybrid.py` modified +114/-65 (179 lines); hunks: -9,6 +9,15; -31,6 +40,35; symbols: _make_stages, GraniteMoeHybridMambaDecoderLayer, __init__
  - `python/sglang/srt/models/granitemoe.py` modified +4/-1 (5 lines); hunks: -118,6 +118,7 @@ def __init__(; -145,7 +146,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granitemoehybrid.py` modified +114/-65; `python/sglang/srt/models/granitemoe.py` modified +4/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granitemoehybrid.py`, `python/sglang/srt/models/granitemoe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42312 - [Refactor] Drop the reduction-skip mechanisms stage boundaries no longer use

- 链接: https://github.com/sgl-project/sglang/pull/42312
- 状态/时间: merged / 2026-10-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granitemoehybrid.py`；关联提交 `7be5e3473cdb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 73 个文件，+290/-429，可读 patch 1678 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granitemoehybrid.py` modified +26/-28 (54 lines); hunks: -155,21 +155,20 @@ def forward(; -339,21 +338,20 @@ def forward(; symbols: forward, GraniteMoeHybridAttention，涉及 `forward, GraniteMoeHybridAttention`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granitemoehybrid.py` modified +26/-28 (54 lines); hunks: -155,21 +155,20 @@ def forward(; -339,21 +338,20 @@ def forward(; symbols: forward, GraniteMoeHybridAttention
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granitemoehybrid.py` modified +26/-28
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granitemoehybrid.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42481 - [Refactor] Build layer stacks in order with append_stages

- 链接: https://github.com/sgl-project/sglang/pull/42481
- 状态/时间: merged / 2026-10-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granitemoehybrid.py`；关联提交 `1f299e9f2f34`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 96 个文件，+1848/-1293，可读 patch 5539 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granitemoehybrid.py` modified +5/-11 (16 lines); hunks: -11,9 +11,9; -40,13 +40,13; symbols: _make_stages, __init__, _scale_output，涉及 `_make_stages, __init__, _scale_output`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granitemoehybrid.py` modified +5/-11 (16 lines); hunks: -11,9 +11,9; -40,13 +40,13; symbols: _make_stages, __init__, _scale_output
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granitemoehybrid.py` modified +5/-11
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granitemoehybrid.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42588 - [Refactor] Retain process groups in parallel linear layers

- 链接: https://github.com/sgl-project/sglang/pull/42588
- 状态/时间: merged / 2026-10-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granite.py`；关联提交 `64c7f65eaccc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 55 个文件，+1244/-738，可读 patch 3897 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granite.py` modified +3/-1 (4 lines); hunks: -79,7 +79,9 @@ def build_attention_sinks(num_heads: int) -> nn.Parameter:; symbols: build_attention_sinks，涉及 `build_attention_sinks`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granite.py` modified +3/-1 (4 lines); hunks: -79,7 +79,9 @@ def build_attention_sinks(num_heads: int) -> nn.Parameter:; symbols: build_attention_sinks
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/granite.py
@@ -79,7 +79,9 @@ def build_attention_sinks(num_heads: int) -> nn.Parameter:
-    set_weight_attrs(sinks, {"weight_loader": sharded_weight_loader(0)})
+    set_weight_attrs(
+        sinks, {"weight_loader": sharded_weight_loader(0, parallel_group="tp")}
+    )
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granite.py` modified +3/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granite.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43460 - [Refactor] Declare every model's stages from a shared function and drop the meta-device neighbour build

- 链接: https://github.com/sgl-project/sglang/pull/43460
- 状态/时间: merged / 2026-10-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granitemoehybrid.py`；关联提交 `234ccba7f625`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 65 个文件，+1404/-1072，可读 patch 4300 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granitemoehybrid.py` modified +33/-23 (56 lines); hunks: -1,3 +1,4; -40,29 +41,37; symbols: _make_stages, _has_moe, stage_facts, GraniteMoeHybridMambaDecoderLayer，涉及 `_make_stages, _has_moe, stage_facts`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granitemoehybrid.py` modified +33/-23 (56 lines); hunks: -1,3 +1,4; -40,29 +41,37; symbols: _make_stages, _has_moe, stage_facts, GraniteMoeHybridMambaDecoderLayer
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granitemoehybrid.py` modified +33/-23
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granitemoehybrid.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43688 - [Fix] Adapt to transformers 5.18 / 5.19 changes

- 链接: https://github.com/sgl-project/sglang/pull/43688
- 状态/时间: merged / 2026-10-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/granitemoehybrid.py`；关联提交 `166b4ae7fcd7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+39/-58，可读 patch 181 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/configs/granitemoehybrid.py` modified +1/-2 (3 lines); hunks: -272,8 +272,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/configs/granitemoehybrid.py` modified +1/-2 (3 lines); hunks: -272,8 +272,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/configs/granitemoehybrid.py
@@ -272,8 +272,7 @@ def __init__(
-        # HF's `PreTrainedConfig.validate_layer_type` rewrites layer_types to
-        # transformers >= 5.15 schema, so map them back afterwards.
+        # `PreTrainedConfig` rewrites legacy layer_types on init, so map them back.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/configs/granitemoehybrid.py` modified +1/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/configs/granitemoehybrid.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44993 - [Refactor] moe: Derive layer contracts from the selected quant method

- 链接: https://github.com/sgl-project/sglang/pull/44993
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granitemoe.py`；关联提交 `4f8f06faf3ac`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 95 个文件，+2599/-372，可读 patch 4583 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granitemoe.py` modified +1/-0 (1 lines); hunks: -150,6 +150,7 @@ def __init__(; symbols: __init__, forward，涉及 `__init__, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granitemoe.py` modified +1/-0 (1 lines); hunks: -150,6 +150,7 @@ def __init__(; symbols: __init__, forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/granitemoe.py
@@ -150,6 +150,7 @@ def __init__(
+        self.topk.bind_runner_backend(self.experts.runner_backend)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granitemoe.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granitemoe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #46481 - [Chore] ci: Update test est_time values

- 链接: https://github.com/sgl-project/sglang/pull/46481
- 状态/时间: merged / 2026-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/models/test_granitemoe_split_expert_loading.py`；关联提交 `fb40bdcff3b5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1142 个文件，+1170/-1170，可读 patch 10330 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_granitemoe_split_expert_loading.py` modified +1/-1 (2 lines); hunks: -11,7 +11,7。
- 代码 diff 细节:
  - `test/registered/unit/models/test_granitemoe_split_expert_loading.py` modified +1/-1 (2 lines); hunks: -11,7 +11,7
- 关键代码摘录:

```diff
diff -- test/registered/unit/models/test_granitemoe_split_expert_loading.py
@@ -11,7 +11,7 @@
-register_cpu_ci(est_time=6, suite="base-a-test-cpu")
+register_cpu_ci(est_time=10, suite="base-a-test-cpu")
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_granitemoe_split_expert_loading.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_granitemoe_split_expert_loading.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41289 - [Fix] compressed-tensors: Serve split-expert MXFP4 MoE via FP4 Marlin

- 链接: https://github.com/sgl-project/sglang/pull/41289
- 状态/时间: merged / 2026-10-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granitemoe.py`；关联提交 `bb4bb0138172`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+784/-62，可读 patch 1224 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granitemoe.py` modified +4/-0 (4 lines); hunks: -148,6 +148,10 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granitemoe.py` modified +4/-0 (4 lines); hunks: -148,6 +148,10 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/granitemoe.py
@@ -148,6 +148,10 @@ def __init__(
+            # granitemoe_load_split_experts maps llmcompressor's per-expert
+            # tensors onto the `_packed` param names, which Mxfp4MoEMethod
+            # does not register.
+            serves_fused_mxfp4=False,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granitemoe.py` modified +4/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granitemoe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48781 - [Refactor] utils: Split `common.py` into topic modules and owner packages

- 链接: https://github.com/sgl-project/sglang/pull/48781
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoe.py`, `python/sglang/srt/models/granitemoehybrid.py`；关联提交 `6b13469f91d6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 586 个文件，+6036/-5598，可读 patch 13352 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granite.py` modified +1/-1 (2 lines); hunks: -38,6 +38,7; -48,7 +49,6；`python/sglang/srt/models/granitemoe.py` modified +1/-1 (2 lines); hunks: -21,6 +21,7; -30,7 +31,6；`python/sglang/srt/models/granitemoehybrid.py` modified +1/-1 (2 lines); hunks: -27,6 +27,7; -36,7 +37,6。
- 代码 diff 细节:
  - `python/sglang/srt/models/granite.py` modified +1/-1 (2 lines); hunks: -38,6 +38,7; -48,7 +49,6
  - `python/sglang/srt/models/granitemoe.py` modified +1/-1 (2 lines); hunks: -21,6 +21,7; -30,7 +31,6
  - `python/sglang/srt/models/granitemoehybrid.py` modified +1/-1 (2 lines); hunks: -27,6 +27,7; -36,7 +37,6
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granite.py` modified +1/-1; `python/sglang/srt/models/granitemoe.py` modified +1/-1; `python/sglang/srt/models/granitemoehybrid.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoe.py`, `python/sglang/srt/models/granitemoehybrid.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48827 - [Refactor] utils: Keep sglang.srt and sglang.kernels off sglang.utils

- 链接: https://github.com/sgl-project/sglang/pull/48827
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granite.py`；关联提交 `44da79bf1ecc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 72 个文件，+363/-290，可读 patch 1762 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granite.py` modified +2/-2 (4 lines); hunks: -20,6 +20,7; -49,7 +50,6; symbols: get_weights_by_name，涉及 `get_weights_by_name`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granite.py` modified +2/-2 (4 lines); hunks: -20,6 +20,7; -49,7 +50,6; symbols: get_weights_by_name
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granite.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granite.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #49600 - [Feat] function_call: Add granite_toolcall_parser for Granite 4.2

- 链接: https://github.com/sgl-project/sglang/pull/49600
- 状态/时间: merged / 2026-11-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx`, `python/sglang/srt/function_call/granite_toolcall_detector.py`, `test/registered/unit/function_call/test_granite_toolcall_detector.py`；关联提交 `0745bfe49b85`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+738/-37，可读 patch 907 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/function_call/granite_toolcall_detector.py` added +416/-0 (416 lines); hunks: -0,0 +1,416; symbols: GraniteToolCallDetector, __init__, has_tool_call, _lookup_param_schema，涉及 `GraniteToolCallDetector, __init__, has_tool_call`；`test/registered/unit/function_call/test_granite_toolcall_detector.py` added +195/-0 (195 lines); hunks: -0,0 +1,195; symbols: _call, _assemble, TestGraniteToolCallDetector, setUp，涉及 `_call, _assemble, TestGraniteToolCallDetector`；`docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` modified +2/-2 (4 lines); hunks: -100,7 +100,7 @@ import { Playground } from "/src/snippets/_playground.jsx";; -174,7 +174,7 @@ Answer:。
- 代码 diff 细节:
  - `python/sglang/srt/function_call/granite_toolcall_detector.py` added +416/-0 (416 lines); hunks: -0,0 +1,416; symbols: GraniteToolCallDetector, __init__, has_tool_call, _lookup_param_schema
  - `test/registered/unit/function_call/test_granite_toolcall_detector.py` added +195/-0 (195 lines); hunks: -0,0 +1,195; symbols: _call, _assemble, TestGraniteToolCallDetector, setUp
  - `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` modified +2/-2 (4 lines); hunks: -100,7 +100,7 @@ import { Playground } from "/src/snippets/_playground.jsx";; -174,7 +174,7 @@ Answer:
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/function_call/granite_toolcall_detector.py` added +416/-0
  - tests: `test/registered/unit/function_call/test_granite_toolcall_detector.py` added +195/-0
  - docs: `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` modified +2/-2
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/function_call/test_granite_toolcall_detector.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45898 - [Fix] granitemoe: Declare packed_modules_mapping so per-projection quant targets match qkv_proj

- 链接: https://github.com/sgl-project/sglang/pull/45898
- 状态/时间: merged / 2026-11-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granitemoe.py`；关联提交 `6f5e302243c8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+9/-0，可读 patch 16 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granitemoe.py` modified +9/-0 (9 lines); hunks: -439,6 +439,15 @@ def forward(; symbols: forward, GraniteMoeForCausalLM，涉及 `forward, GraniteMoeForCausalLM`。
- 代码 diff 细节:
  - `python/sglang/srt/models/granitemoe.py` modified +9/-0 (9 lines); hunks: -439,6 +439,15 @@ def forward(; symbols: forward, GraniteMoeForCausalLM
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granitemoe.py` modified +9/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granitemoe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50106 - [Feat] cli: Export Cookbook commands for every config-driven LLM/VLM page

- 链接: https://github.com/sgl-project/sglang/pull/50106
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/cli/_commands/ibm-granite--granite-4.2-30b.json`, `python/sglang/cli/_commands/ibm-granite--granite-4.2-3b.json`, `python/sglang/cli/_commands/ibm-granite--granite-4.2-8b.json`；关联提交 `b1970bc473cf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 139 个文件，+1357/-137，可读 patch 1738 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/cli/_commands/ibm-granite--granite-4.2-30b.json` added +4/-0 (4 lines); hunks: -0,0 +1,4；`python/sglang/cli/_commands/ibm-granite--granite-4.2-3b.json` added +4/-0 (4 lines); hunks: -0,0 +1,4；`python/sglang/cli/_commands/ibm-granite--granite-4.2-8b.json` added +4/-0 (4 lines); hunks: -0,0 +1,4。
- 代码 diff 细节:
  - `python/sglang/cli/_commands/ibm-granite--granite-4.2-30b.json` added +4/-0 (4 lines); hunks: -0,0 +1,4
  - `python/sglang/cli/_commands/ibm-granite--granite-4.2-3b.json` added +4/-0 (4 lines); hunks: -0,0 +1,4
  - `python/sglang/cli/_commands/ibm-granite--granite-4.2-8b.json` added +4/-0 (4 lines); hunks: -0,0 +1,4
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/cli/_commands/ibm-granite--granite-4.2-30b.json` added +4/-0; `python/sglang/cli/_commands/ibm-granite--granite-4.2-3b.json` added +4/-0; `python/sglang/cli/_commands/ibm-granite--granite-4.2-8b.json` added +4/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/cli/_commands/ibm-granite--granite-4.2-30b.json`, `python/sglang/cli/_commands/ibm-granite--granite-4.2-3b.json`, `python/sglang/cli/_commands/ibm-granite--granite-4.2-8b.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50804 - [Refactor] models: Fix silent failures and prune dead code in srt models and layers (2/4)

- 链接: https://github.com/sgl-project/sglang/pull/50804
- 状态/时间: merged / 2026-11-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/granitemoehybrid.py`, `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoehybrid.py`；关联提交 `b1ef3a60797a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 311 个文件，+3324/-5988，可读 patch 15825 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/granitemoehybrid.py` modified +15/-40 (55 lines); hunks: -24,6 +24,9; -38,7 +41,11; symbols: _has_moe, __init__, GraniteMoeHybridForCausalLM, _load_expert，涉及 `_has_moe, __init__, GraniteMoeHybridForCausalLM`；`python/sglang/srt/models/granite.py` modified +0/-13 (13 lines); hunks: -408,19 +408,6 @@ def forward(; symbols: forward, get_module_name_from_weight_name, get_num_params, load_weights，涉及 `forward, get_module_name_from_weight_name, get_num_params`；`python/sglang/srt/configs/granitemoehybrid.py` modified +0/-3 (3 lines); hunks: -15,13 +15,10。
- 代码 diff 细节:
  - `python/sglang/srt/models/granitemoehybrid.py` modified +15/-40 (55 lines); hunks: -24,6 +24,9; -38,7 +41,11; symbols: _has_moe, __init__, GraniteMoeHybridForCausalLM, _load_expert
  - `python/sglang/srt/models/granite.py` modified +0/-13 (13 lines); hunks: -408,19 +408,6 @@ def forward(; symbols: forward, get_module_name_from_weight_name, get_num_params, load_weights
  - `python/sglang/srt/configs/granitemoehybrid.py` modified +0/-3 (3 lines); hunks: -15,13 +15,10
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/granitemoehybrid.py` modified +15/-40; `python/sglang/srt/models/granite.py` modified +0/-13; `python/sglang/srt/configs/granitemoehybrid.py` modified +0/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/granitemoehybrid.py`, `python/sglang/srt/models/granite.py`, `python/sglang/srt/configs/granitemoehybrid.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50798 - [Doc] [Intel] cookbook: add validated Xeon recipes for 21 autoregressive models

- 链接: https://github.com/sgl-project/sglang/pull/50798
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`；关联提交 `80dc25fdc0b3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+375/-22，可读 patch 777 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +57/-1 (58 lines); hunks: -3,7 +3,11 @@ export const config = {; -63,7 +67,9 @@ export const config = {。
- 代码 diff 细节:
  - `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +57/-1 (58 lines); hunks: -3,7 +3,11 @@ export const config = {; -63,7 +67,9 @@ export const config = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +57/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #47370 - [Doc] [XPU] Cookbook: Update to the cookbook for models supported by Intel Arc Pro B-Series GPUs

- 链接: https://github.com/sgl-project/sglang/pull/47370
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`；关联提交 `f0df902bf48b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 22 个文件，+340/-50，可读 patch 866 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +29/-3 (32 lines); hunks: -3,11 +3,12 @@ export const config = {; -112,6 +113,31 @@ export const config = {。
- 代码 diff 细节:
  - `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +29/-3 (32 lines); hunks: -3,11 +3,12 @@ export const config = {; -112,6 +113,31 @@ export const config = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +29/-3
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #54271 - [Doc] cookbook: Browse models by modality and use case from page tags

- 链接: https://github.com/sgl-project/sglang/pull/54271
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx`；关联提交 `ae39f65932c2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 210 个文件，+1404/-215，可读 patch 3140 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/IBM/Granite-4.2.mdx
@@ -2,6 +2,7 @@
+modalities: [text]
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` modified +1/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #53957 - [Chore] ci: Update test est_time values

- 链接: https://github.com/sgl-project/sglang/pull/53957
- 状态/时间: merged / 2026-12-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/function_call/test_granite_toolcall_detector.py`, `test/registered/unit/models/test_granitemoe_split_expert_loading.py`；关联提交 `22a8bda2c80b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1259 个文件，+1284/-1284，可读 patch 11371 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/function_call/test_granite_toolcall_detector.py` modified +1/-1 (2 lines); hunks: -10,7 +10,7; symbols: _call，涉及 `_call`；`test/registered/unit/models/test_granitemoe_split_expert_loading.py` modified +1/-1 (2 lines); hunks: -11,7 +11,7。
- 代码 diff 细节:
  - `test/registered/unit/function_call/test_granite_toolcall_detector.py` modified +1/-1 (2 lines); hunks: -10,7 +10,7; symbols: _call
  - `test/registered/unit/models/test_granitemoe_split_expert_loading.py` modified +1/-1 (2 lines); hunks: -11,7 +11,7
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/function_call/test_granite_toolcall_detector.py` modified +1/-1; `test/registered/unit/models/test_granitemoe_split_expert_loading.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/function_call/test_granite_toolcall_detector.py`, `test/registered/unit/models/test_granitemoe_split_expert_loading.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #56084 - [Refactor] model_loader: Move WeightsMapper and AutoWeightsLoader out of models/utils.py

- 状态/时间: merged / 2026-12-07T22:50:30Z

加载器与模型实现以前通过 models 包取得权重名映射和自动加载器，现在统一从 model_loader.auto_loader 引入。应同时检查模块导入与使用重映射名称的权重加载。此次迁移本身不能用来估计服务速度变化。

`from sglang.srt.model_loader.auto_loader import WeightsMapper` · [改动源码: `python/sglang/srt/layers/quantization/base_config.py`](https://github.com/sgl-project/sglang/blob/ff9b508f36b3d6ab5a26ec63e902e2a2389325a5/python/sglang/srt/layers/quantization/base_config.py) · [完整补丁 1,231 行，42 个文件，+290/−286](https://github.com/sgl-project/sglang/pull/56084/files)

### PR #54980 - [Doc] [Intel] cookbook: add validated Xeon recipes for 10 autoregressive and VLA models

- 链接: https://github.com/sgl-project/sglang/pull/54980
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`；关联提交 `f35b8b9cd24d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 13 个文件，+181/-26，可读 patch 421 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +0/-1 (1 lines); hunks: -68,7 +68,6 @@ export const config = {。
- 代码 diff 细节:
  - `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +0/-1 (1 lines); hunks: -68,7 +68,6 @@ export const config = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/ibm-granite/granite-4.2.jsx
@@ -68,7 +68,6 @@ export const config = {
-    normalizeDeltas: (deltas, derived, base) => base.hw === "xeon" ? {} : deltas,
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +0/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #57391 - [Refactor] benchmark: Rename the three entries and remove `offline_throughput`

- 链接: https://github.com/sgl-project/sglang/pull/57391
- 状态/时间: merged / 2026-12-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`；关联提交 `c1e8dcc57aa1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 352 个文件，+8440/-8966，可读 patch 17764 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +1/-1 (2 lines); hunks: -44,7 +44,7 @@ export const config = {；`python/sglang/srt/models/torch_native_llama.py` modified +2/-2 (4 lines); hunks: -30,10 +30,10；`python/sglang/srt/models/zaya.py` modified +1/-1 (2 lines); hunks: -497,7 +497,7 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/benchmark/serving.py` modified +13/-2915 (2928 lines)。
- 代码 diff 细节:
  - `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +1/-1 (2 lines); hunks: -44,7 +44,7 @@ export const config = {
  - `python/sglang/srt/models/torch_native_llama.py` modified +2/-2 (4 lines); hunks: -30,10 +30,10
  - `python/sglang/srt/models/zaya.py` modified +1/-1 (2 lines); hunks: -497,7 +497,7 @@ def __init__(; symbols: __init__
  - `python/sglang/benchmark/serving.py` modified +13/-2915 (2928 lines)
  - `python/sglang/benchmark/server_traffic.py` added +2923/-0 (2923 lines)
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx` modified +1/-1
  - runtime: `python/sglang/srt/models/torch_native_llama.py` modified +2/-2; `python/sglang/srt/models/zaya.py` modified +1/-1; `python/sglang/benchmark/serving.py` modified +13/-2915; `python/sglang/benchmark/server_traffic.py` added +2923/-0; `python/sglang/benchmark/one_batch_server.py` modified +15/-1839; `python/sglang/benchmark/server_batch.py` added +1845/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/torch_native_llama.py`, `python/sglang/srt/models/zaya.py`, `python/sglang/benchmark/serving.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #57938 - [Doc] cookbook: Link recipe and directory tags to matching models

- 链接: https://github.com/sgl-project/sglang/pull/57938
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx`；关联提交 `3babbdb3af84`
- 自动提取（不是人工审计）: GitHub files API，198 个文件，+956/-577，可读补丁 3352 行。

- `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx` modified +3/-0 (3 lines); hunks: -3,8 +3,11 @@ title: Granite 4.2

```diff
diff -- docs/cookbook/autoregressive/IBM/Granite-4.2.mdx
@@ -3,8 +3,11 @@ title: Granite 4.2
+capabilities: [reasoning, tool-calling]
+<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=reasoning">Reasoning</a><a href="/cookbook
```

### PR #51581 - [Perf] moe: Load fused expert tensors in one copy

- 链接: https://github.com/sgl-project/sglang/pull/51581
- 状态/时间: merged / 2026-12-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granitemoe.py`, `test/registered/unit/models/test_granitemoe_split_expert_loading.py`；关联提交 `025d7e90dd3f`
- 自动提取（不是人工审计）: GitHub files API，10 个文件，+567/-130，可读补丁 963 行。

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

- 链接: https://github.com/sgl-project/sglang/pull/56777
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`；关联提交 `0b364f07b9ef`
- 自动提取（不是人工审计）: GitHub files API，3 个文件，+114/-17，可读补丁 274 行。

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

- 链接: https://github.com/sgl-project/sglang/pull/58989
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`；关联提交 `6db9b2958649`
- 自动提取（不是人工审计）: GitHub files API，268 个文件，+17824/-17086，可读补丁 38126 行。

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

- 链接: https://github.com/sgl-project/sglang/pull/54341
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/manual/ascend/llm_models/test_npu_granite_4_2_3b.py`；关联提交 `fbffa4487bef`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+32/-0，可读补丁 40 行。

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

- 链接: https://github.com/sgl-project/sglang/pull/58324
- 状态/时间: merged / 2026-12-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/IBM/Granite-4.2.mdx`, `docs/src/snippets/configs/ibm-granite/granite-4.2.jsx`；关联提交 `7ee124b5277c`
- 自动提取（不是人工审计）: GitHub files API，57 个文件，+158/-136，可读补丁 846 行。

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

- 链接: https://github.com/sgl-project/sglang/pull/59086
- 状态/时间: merged / 2026-12-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/granite.py`, `python/sglang/srt/models/granitemoe.py`, `python/sglang/srt/models/granitemoehybrid.py`；关联提交 `38aa6c343b0e`
- 自动提取（不是人工审计）: GitHub files API，331 个文件，+7634/-15000，可读补丁 36306 行。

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

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
