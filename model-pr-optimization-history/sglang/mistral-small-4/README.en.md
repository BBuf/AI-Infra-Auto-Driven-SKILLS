# SGLang Mistral Small 4 Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/cards/providers/mistral.svg` | no retained PR matched this path |
| `docs/cookbook/autoregressive/Mistral/Devstral-2.mdx` | no retained PR matched this path |
| `docs/cookbook/autoregressive/Mistral/Ministral-3.mdx` | no retained PR matched this path |
| `docs/cookbook/autoregressive/Mistral/Mistral-5.mdx` | [#59462](https://github.com/sgl-project/sglang/pull/59462) |
| `docs/cookbook/autoregressive/Mistral/Mistral-Medium-3.5.mdx` | no retained PR matched this path |
| `docs/cookbook/autoregressive/Mistral/Mistral-Small-4.mdx` | no retained PR matched this path |
| `docs/src/snippets/configs/mistralai/devstral-2.jsx` | no retained PR matched this path |
| `docs/src/snippets/configs/mistralai/ministral-3.jsx` | no retained PR matched this path |
| `docs/src/snippets/configs/mistralai/mistral-5-benchmarks.jsx` | [#59462](https://github.com/sgl-project/sglang/pull/59462) |
| `docs/src/snippets/configs/mistralai/mistral-5.jsx` | [#59462](https://github.com/sgl-project/sglang/pull/59462) |
| `docs/src/snippets/configs/mistralai/mistral-medium-3-5.jsx` | no retained PR matched this path |
| `docs/src/snippets/configs/mistralai/mistral-small-4.jsx` | no retained PR matched this path |
| `python/sglang/cli/_commands/mistralai--NemoChonk-Flash-422B-A24B-Preview.json` | [#59462](https://github.com/sgl-project/sglang/pull/59462) |
| `python/sglang/cli/_commands/mistralai--NemoChonk-Nano-95B-A7B-Preview.json` | [#59462](https://github.com/sgl-project/sglang/pull/59462) |
| `python/sglang/srt/configs/mistral_large_5.py` | [#60501](https://github.com/sgl-project/sglang/pull/60501) |
| `python/sglang/srt/function_call/mistral_detector.py` | [#6597](https://github.com/sgl-project/sglang/pull/6597), [#14921](https://github.com/sgl-project/sglang/pull/14921), [#20708](https://github.com/sgl-project/sglang/pull/20708), [#47271](https://github.com/sgl-project/sglang/pull/47271) |
| `python/sglang/srt/hf_transformers/mistral_utils.py` | [#47271](https://github.com/sgl-project/sglang/pull/47271), [#56973](https://github.com/sgl-project/sglang/pull/56973), [#58617](https://github.com/sgl-project/sglang/pull/58617), [#60501](https://github.com/sgl-project/sglang/pull/60501) |
| `python/sglang/srt/layers/quantization/mistral5_mx.py` | [#60501](https://github.com/sgl-project/sglang/pull/60501) |
| `python/sglang/srt/models/ministral3.py` | [#14251](https://github.com/sgl-project/sglang/pull/14251), [#29111](https://github.com/sgl-project/sglang/pull/29111) |
| `python/sglang/srt/models/mistral.py` | [#108](https://github.com/sgl-project/sglang/pull/108), [#5099](https://github.com/sgl-project/sglang/pull/5099), [#39185](https://github.com/sgl-project/sglang/pull/39185), [#45656](https://github.com/sgl-project/sglang/pull/45656) |
| `python/sglang/srt/models/mistral3_reranker.py` | no retained PR matched this path |
| `python/sglang/srt/models/mistral_eagle.py` | [#49680](https://github.com/sgl-project/sglang/pull/49680) |
| `python/sglang/srt/models/mistral_large_3.py` | [#14213](https://github.com/sgl-project/sglang/pull/14213), [#14466](https://github.com/sgl-project/sglang/pull/14466), [#14485](https://github.com/sgl-project/sglang/pull/14485) |
| `python/sglang/srt/models/mistral_large_3_eagle.py` | [#14466](https://github.com/sgl-project/sglang/pull/14466), [#14485](https://github.com/sgl-project/sglang/pull/14485), [#20708](https://github.com/sgl-project/sglang/pull/20708), [#33785](https://github.com/sgl-project/sglang/pull/33785), [#49680](https://github.com/sgl-project/sglang/pull/49680) |
| `python/sglang/srt/models/mistral_large_5.py` | [#60501](https://github.com/sgl-project/sglang/pull/60501), [#60502](https://github.com/sgl-project/sglang/pull/60502) |
| `python/sglang/srt/models/mistral_large_5_indexer.py` | [#60501](https://github.com/sgl-project/sglang/pull/60501) |
| `test/manual/models/test_mistral_large3_basic.py` | no retained PR matched this path |
| `test/registered/e2e/models_large/test_mistral_large3.py` | no retained PR matched this path |
| `test/registered/npu/vlm_models/test_npu_mistral_small_3_1_24b_instruct_2503.py` | no retained PR matched this path |
| `test/registered/unit/constrained/test_mistral_common_xgrammar.py` | [#35215](https://github.com/sgl-project/sglang/pull/35215) |
| `test/registered/unit/function_call/test_mistral_detector.py` | [#21399](https://github.com/sgl-project/sglang/pull/21399), [#47271](https://github.com/sgl-project/sglang/pull/47271) |
| `test/registered/unit/models/test_mistral3_vision_feature.py` | [#39185](https://github.com/sgl-project/sglang/pull/39185), [#45656](https://github.com/sgl-project/sglang/pull/45656) |
| `test/registered/unit/multimodal/test_mistral3_bare_tekken_processor.py` | [#58617](https://github.com/sgl-project/sglang/pull/58617) |
| `test/registered/unit/tokenizer/test_mistral_empty_assistant.py` | [#35915](https://github.com/sgl-project/sglang/pull/35915) |

## PR Coverage Summary

- Git timeline checked through [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3) on 2026-12-26
- Git-traced PRs: 23
- Extra PRs preserved from existing docs: 13
- Total PRs in this document: 36
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2024-01-26 | [#108](https://github.com/sgl-project/sglang/pull/108) | merged | Fix Mistral model loading | `python/sglang/srt/models/mistral.py` |
| 2025-05-17 | [#5099](https://github.com/sgl-project/sglang/pull/5099) | merged | model(vlm): mistral 3.1 | `python/sglang/srt/models/mistral.py` |
| 2025-05-26 | [#6597](https://github.com/sgl-project/sglang/pull/6597) | merged | feat: Improve Mistral and Qwen25 function call parsing | `python/sglang/srt/function_call/mistral_detector.py` |
| 2025-12-04 | [#14213](https://github.com/sgl-project/sglang/pull/14213) | merged | Add Mistral Large 3 support. | `python/sglang/srt/models/mistral_large_3.py` |
| 2025-12-04 | [#14251](https://github.com/sgl-project/sglang/pull/14251) | merged | ministral3 | `python/sglang/srt/models/ministral3.py` |
| 2025-12-05 | [#14466](https://github.com/sgl-project/sglang/pull/14466) | merged | Add Mistral Large 3 Eagle Support | `python/sglang/srt/models/mistral_large_3_eagle.py`, `python/sglang/srt/models/mistral_large_3.py` |
| 2025-12-12 | [#14921](https://github.com/sgl-project/sglang/pull/14921) | merged | update mistral detector | `python/sglang/srt/function_call/mistral_detector.py` |
| 2025-12-13 | [#14485](https://github.com/sgl-project/sglang/pull/14485) | merged | Mistral Large 3 NVFP4 support | `python/sglang/srt/models/mistral_large_3.py`, `python/sglang/srt/models/mistral_large_3_eagle.py` |
| 2025-12-18 | [#15049](https://github.com/sgl-project/sglang/pull/15049) | merged | Mistral Large 3 NVFP4 TRTLLM MoE support | `python/sglang/srt/layers/quantization/compressed_tensors/compressed_tensors_moe.py`, `python/sglang/srt/layers/quantization/utils.py`, `python/sglang/srt/layers/quantization/modelopt_quant.py` |
| 2026-02-03 | [#18065](https://github.com/sgl-project/sglang/pull/18065) | merged | [Bugfix] Fix Mistral Large 3 NVFP4 TRTLLM MoE | `test/registered/8-gpu-models/test_mistral_large3.py`, `python/sglang/srt/layers/quantization/compressed_tensors/compressed_tensors_moe.py` |
| 2026-02-25 | [#15422](https://github.com/sgl-project/sglang/pull/15422) | merged | Flashinfer MOE FP8 support for Mistral Large 3. | `test/registered/8-gpu-models/test_mistral_large3.py`, `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_fp8_moe.py`, `python/sglang/srt/layers/quantization/utils.py` |
| 2026-02-26 | [#19402](https://github.com/sgl-project/sglang/pull/19402) | merged | Fix nightly Mistral-Large-3 NVFP4 accuracy threshold | `test/registered/8-gpu-models/test_mistral_large3.py` |
| 2026-03-18 | [#20708](https://github.com/sgl-project/sglang/pull/20708) | merged | Add Mistral Small 4 (Pixtral) support | `python/sglang/srt/function_call/mistral_detector.py`, `python/sglang/srt/models/mistral_large_3_eagle.py` |
| 2026-03-30 | [#21620](https://github.com/sgl-project/sglang/pull/21620) | merged | fix: Mistral Small 4 fails to start due to config/weight format mismatch | `test/registered/models/test_ministral4_models.py`, `python/sglang/srt/server_args.py` |
| 2026-04-06 | [#21399](https://github.com/sgl-project/sglang/pull/21399) | merged | [CI] Add unit tests for function_call detectors (hermes, llama32, mistral) | `test/registered/unit/function_call/test_mistral_detector.py` |
| 2026-05-16 | [#25407](https://github.com/sgl-project/sglang/pull/25407) | merged | Fix Mistral Large 3 nightly test | `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4_moe.py` |
| 2026-05-19 | [#24611](https://github.com/sgl-project/sglang/pull/24611) | merged | Opt Mistral Large performace | `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=128,N=1024,device_name=NVIDIA_H100_80GB_HBM3,dtype=fp8_w8a8.json`, `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=128,N=1024,device_name=NVIDIA_H100_80GB_HBM3,dtype=fp8_w8a8_down.json`, `python/sglang/srt/server_args.py` |
| 2026-05-20 | [#25821](https://github.com/sgl-project/sglang/pull/25821) | merged | [Refactor] Rename NSA → DSA: user-facing aliases, file/class/import rename | `python/sglang/srt/layers/attention/nsa/tilelang_kernel.py`, `python/sglang/srt/layers/attention/dsa/tilelang_kernel.py`, `python/sglang/srt/layers/attention/nsa_backend.py` |
| 2026-05-20 | [#25831](https://github.com/sgl-project/sglang/pull/25831) | merged | [Test] Stage-a sanity kits; consolidate core/ + models_e2e/ tests | `test/manual/models/test_nvidia_nemotron_3_nano_archived.py`, `python/sglang/test/kits/server_sanity_kit.py`, `python/sglang/test/kits/basic_scheduler_stress_kit.py` |
| 2026-05-23 | [#23292](https://github.com/sgl-project/sglang/pull/23292) | merged | [CP] 1/N: Support MLA Prefill Context Parallel | `python/sglang/srt/layers/attention/flashattention_backend.py`, `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/layers/utils/cp_utils.py` |
| 2026-06-19 | [#28697](https://github.com/sgl-project/sglang/pull/28697) | merged | [docs] Add B300 cookbook deployment options | `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx`, `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx` |
| 2026-06-25 | [#29111](https://github.com/sgl-project/sglang/pull/29111) | merged | [Bugfix] Fix Ministral3 init argument forwarding | `python/sglang/srt/models/ministral3.py` |
| 2026-07-09 | [#30396](https://github.com/sgl-project/sglang/pull/30396) | merged | Fix garbage output for bare-tekken Mistral checkpoints (e.g. Leanstral) | `python/sglang/srt/utils/hf_transformers/mistral_utils.py` |
| 2026-07-17 | [#31507](https://github.com/sgl-project/sglang/pull/31507) | merged | [Docs] Mistral Medium 3.5 cookbook: replace stale day-0 dev images with latest | `docs_new/cookbook/autoregressive/Mistral/Mistral-Medium-3.5.mdx` |
| 2026-08-06 | [#33785](https://github.com/sgl-project/sglang/pull/33785) | merged | Fix Mistral-Large-3 EAGLE draft skipping DeepseekV2Model.__init__ | `python/sglang/srt/models/mistral_large_3_eagle.py`, `test/registered/8-gpu-models/test_mistral_large3.py` |
| 2026-08-19 | [#35215](https://github.com/sgl-project/sglang/pull/35215) | merged | [Constrained] Support MistralCommon tokenizers in the XGrammar backend | `test/registered/unit/constrained/test_mistral_common_xgrammar.py`, `python/sglang/srt/utils/hf_transformers/mistral_utils.py` |
| 2026-08-24 | [#35915](https://github.com/sgl-project/sglang/pull/35915) | merged | [OpenAI] Drop empty assistant turns for mistral_common tokenizers | `test/registered/unit/tokenizer/test_mistral_empty_assistant.py`, `python/sglang/srt/utils/hf_transformers/mistral_utils.py` |
| 2026-09-18 | [#39185](https://github.com/sgl-project/sglang/pull/39185) | merged | Fix Mistral3 retaining every vision-tower layer to read one | `test/registered/unit/models/test_mistral3_vision_feature.py`, `python/sglang/srt/models/mistral.py` |
| 2026-10-23 | [#45656](https://github.com/sgl-project/sglang/pull/45656) | merged | [Fix] mistral3: Subclass LlavaForConditionalGeneration instead of wrapping it | `test/registered/unit/models/test_mistral3_vision_feature.py`, `python/sglang/srt/models/mistral.py` |
| 2026-12-02 | [#49680](https://github.com/sgl-project/sglang/pull/49680) | merged | [Fix] mistral_eagle: Use mm_input_embeds in the draft's prefill for multimodal requests | `test/registered/unit/models/test_mistral_eagle_mm_embed.py`, `python/sglang/srt/models/mistral_eagle.py`, `python/sglang/srt/models/mistral_large_3_eagle.py` |
| 2026-12-07 | [#47271](https://github.com/sgl-project/sglang/pull/47271) | merged | [Feat] Mistral-Large-4: add model support | `test/registered/unit/function_call/test_mistral_detector.py`, `python/sglang/srt/function_call/mistral_detector.py`, `python/sglang/srt/hf_transformers/mistral_utils.py` |
| 2026-12-12 | [#56973](https://github.com/sgl-project/sglang/pull/56973) | merged | [Fix] sgl-router: honor Mistral thinking on /v1/messages | `python/sglang/srt/hf_transformers/mistral_utils.py` |
| 2026-12-17 | [#58617](https://github.com/sgl-project/sglang/pull/58617) | merged | [Fix] multimodal: Build a PixtralProcessor for bare-tekken Mistral3 checkpoints | `test/registered/unit/multimodal/test_mistral3_bare_tekken_processor.py`, `python/sglang/srt/hf_transformers/mistral_utils.py` |
| 2026-12-18 | [#59462](https://github.com/sgl-project/sglang/pull/59462) | merged | [Doc] cookbook: Add Mistral 5 (Nano and Flash) deployment cookbook | `docs/src/snippets/configs/mistralai/mistral-5.jsx`, `docs/src/snippets/configs/mistralai/mistral-5-benchmarks.jsx`, `docs/cookbook/autoregressive/Mistral/Mistral-5.mdx` |
| 2026-12-24 | [#60501](https://github.com/sgl-project/sglang/pull/60501) | merged | [Feat] mistral_large_5: Support Mistral 5 (Nano & Flash) on Nemotron Shortcut with Sparse MQA, MX experts & fused kernels | `python/sglang/srt/models/mistral_large_5.py`, `python/sglang/srt/configs/mistral_large_5.py`, `python/sglang/srt/layers/quantization/mistral5_mx.py` |
| 2026-12-25 | [#60502](https://github.com/sgl-project/sglang/pull/60502) | merged | [Perf] mistral_large_5: Enable text prefill BCG and Sparse MQA draft-extend CUDA graphs | `python/sglang/srt/models/mistral_large_5.py` |

## Per-PR Diff Audit Cards

### PR #108 - Fix Mistral model loading

- Link: https://github.com/sgl-project/sglang/pull/108
- Status/date: merged / 2024-01-26
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mistral.py`; associated commits `cd6872334e9e`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +10/-0, 11 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Fix Mistral model loading"; model line: Mistral Small 4; category: bug fix; main diff: `python/sglang/srt/models/mistral.py`; technical summary: Covers "Fix Mistral model loading"; the main implementation surface is `python/sglang/srt/models/mistral.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/mistral.py` added +10/-0 (10 lines); hunks: -0,0 +1,10; symbols: MistralForCausalLM, __init__, touching `MistralForCausalLM, __init__`.
- Code diff details:
  - `python/sglang/srt/models/mistral.py` added +10/-0 (10 lines); hunks: -0,0 +1,10; symbols: MistralForCausalLM, __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/mistral.py
@@ -0,0 +1,10 @@
+"""Inference-only Mistral model."""
+from sglang.srt.models.llama2 import LlamaForCausalLM
+class MistralForCausalLM(LlamaForCausalLM):
+    def __init__(self, *args, **kwargs):
+        super().__init__(*args, **kwargs)
+EntryClass = MistralForCausalLM
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/mistral.py` added +10/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/mistral.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #5099 - model(vlm): mistral 3.1

- Link: https://github.com/sgl-project/sglang/pull/5099
- Status/date: merged / 2025-05-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mistral.py`; associated commits `64825b839521`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 6 files, +152/-21, 272 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "model(vlm): mistral 3.1"; model line: Mistral Small 4; category: model implementation change; main diff: `python/sglang/srt/models/mistral.py`; technical summary: Covers "model(vlm): mistral 3.1"; the main implementation surface is `python/sglang/srt/models/mistral.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/mistral.py` modified +71/-1 (72 lines); hunks: -13,11 +13,81; symbols: MistralForCausalLM, Mistral3ForConditionalGeneration, __init__, get_image_feature, touching `MistralForCausalLM, Mistral3ForConditionalGeneration, __init__`.
- Code diff details:
  - `python/sglang/srt/models/mistral.py` modified +71/-1 (72 lines); hunks: -13,11 +13,81; symbols: MistralForCausalLM, Mistral3ForConditionalGeneration, __init__, get_image_feature
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/mistral.py
@@ -13,11 +13,81 @@
+from typing import List, Union
+import torch
+from transformers.models.mistral3.modeling_mistral3 import Mistral3MultiModalProjector
+from sglang.srt.managers.schedule_batch import MultimodalDataItem
-EntryClass = MistralForCausalLM
+class Mistral3ForConditionalGeneration:
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/mistral.py` modified +71/-1
- Risk and verification: The diff ships test coverage in `test/srt/test_vision_openai_server.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #6597 - feat: Improve Mistral and Qwen25 function call parsing

- Link: https://github.com/sgl-project/sglang/pull/6597
- Status/date: merged / 2025-05-26
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/function_call/mistral_detector.py`; associated commits `16f69b1f65c6`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 7 files, +318/-61, 529 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "feat: Improve Mistral and Qwen25 function call parsing"; model line: Mistral Small 4; category: model implementation change; main diff: `python/sglang/srt/function_call/mistral_detector.py`; technical summary: Covers "feat: Improve Mistral and Qwen25 function call parsing"; the main implementation surface is `python/sglang/srt/function_call/mistral_detector.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/function_call/mistral_detector.py` modified +72/-26 (98 lines); hunks: -1,4 +1,5; -11,12 +12,14; symbols: MistralDetector, __init__, has_tool_call, _clean_text, touching `MistralDetector, __init__, has_tool_call`.
- Code diff details:
  - `python/sglang/srt/function_call/mistral_detector.py` modified +72/-26 (98 lines); hunks: -1,4 +1,5; -11,12 +12,14; symbols: MistralDetector, __init__, has_tool_call, _clean_text
- Key code excerpts:

```diff
diff -- python/sglang/srt/function_call/mistral_detector.py
@@ -1,4 +1,5 @@
+import logging
@@ -11,12 +12,14 @@
+logger = logging.getLogger(__name__)
-      [TOOL_CALLS] [{"name":"xxx", "arguments":{...}}]
+      [TOOL_CALLS] [{"name":"func1", "arguments":{...}}, {"name":"func2", "arguments":{...}}]
@@ -32,21 +35,6 @@ def has_tool_call(self, text: str) -> bool:
```

- Reviewed files:
  - runtime: `python/sglang/srt/function_call/mistral_detector.py` modified +72/-26
- Risk and verification: The diff ships test coverage in `test/srt/test_function_call_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #14213 - Add Mistral Large 3 support.

- Link: https://github.com/sgl-project/sglang/pull/14213
- Status/date: merged / 2025-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mistral_large_3.py`; associated commits `842807843671`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 16 files, +1400/-120, 2012 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Add Mistral Large 3 support."; model line: Mistral Small 4; category: model support/runtime entry; main diff: `python/sglang/srt/models/mistral_large_3.py`; technical summary: Covers "Add Mistral Large 3 support."; the main implementation surface is `python/sglang/srt/models/mistral_large_3.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/mistral_large_3.py` added +81/-0 (81 lines); hunks: -0,0 +1,81; symbols: MistralLarge3ForCausalLM, load_weights, _iterable_remap_mistral_to_ds, touching `MistralLarge3ForCausalLM, load_weights, _iterable_remap_mistral_to_ds`.
- Code diff details:
  - `python/sglang/srt/models/mistral_large_3.py` added +81/-0 (81 lines); hunks: -0,0 +1,81; symbols: MistralLarge3ForCausalLM, load_weights, _iterable_remap_mistral_to_ds
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/mistral_large_3.py
@@ -0,0 +1,81 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from collections.abc import Iterable
+import regex as re
+import torch
+from sglang.srt.models.deepseek_v2 import DeepseekV3ForCausalLM
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/mistral_large_3.py` added +81/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/configs/model_config.py`, `python/sglang/srt/layers/attention/trtllm_mla_backend.py`, `python/sglang/srt/layers/quantization/compressed_tensors/compressed_tensors.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #14251 - ministral3

- Link: https://github.com/sgl-project/sglang/pull/14251
- Status/date: merged / 2025-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/ministral3.py`; associated commits `6d37e7088337`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 14 files, +245/-26, 405 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "ministral3"; model line: Mistral Small 4; category: model implementation change; main diff: `python/sglang/srt/models/ministral3.py`; technical summary: Covers "ministral3"; the main implementation surface is `python/sglang/srt/models/ministral3.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/ministral3.py` added +157/-0 (157 lines); hunks: -0,0 +1,157; symbols: _get_llama_4_attn_scale, Ministral3Attention, __init__, forward, touching `_get_llama_4_attn_scale, Ministral3Attention, __init__`.
- Code diff details:
  - `python/sglang/srt/models/ministral3.py` added +157/-0 (157 lines); hunks: -0,0 +1,157; symbols: _get_llama_4_attn_scale, Ministral3Attention, __init__, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/ministral3.py
@@ -0,0 +1,157 @@
+from typing import Any, Dict, Optional
+import torch
+from transformers import PretrainedConfig
+from sglang.srt.layers.quantization.base_config import QuantizationConfig
+from sglang.srt.model_executor.forward_batch_info import ForwardBatch
+from sglang.srt.models.llama import (
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/ministral3.py` added +157/-0
- Risk and verification: The diff ships test coverage in `test/srt/models/test_ministral3_models.py`, `test/srt/run_suite.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #14466 - Add Mistral Large 3 Eagle Support

- Link: https://github.com/sgl-project/sglang/pull/14466
- Status/date: merged / 2025-12-05
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mistral_large_3.py`, `python/sglang/srt/models/mistral_large_3_eagle.py`; associated commits `205f041e9619`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 9 files, +313/-62, 550 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Add Mistral Large 3 Eagle Support"; model line: Mistral Small 4; category: model support/runtime entry; main diff: `python/sglang/srt/models/mistral_large_3_eagle.py`, `python/sglang/srt/models/mistral_large_3.py`; technical summary: Covers "Add Mistral Large 3 Eagle Support"; the main implementation surface is `python/sglang/srt/models/mistral_large_3_eagle.py`, `python/sglang/srt/models/mistral_large_3.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/mistral_large_3_eagle.py` added +105/-0 (105 lines); hunks: -0,0 +1,105; symbols: MistralLarge3Model, __init__, forward, MistralLarge3ForCausalLMEagle, touching `MistralLarge3Model, __init__, forward`; `python/sglang/srt/models/mistral_large_3.py` modified +0/-3 (3 lines); hunks: -72,9 +72,6 @@ def _iterable_remap_mistral_to_ds(; symbols: _iterable_remap_mistral_to_ds, touching `_iterable_remap_mistral_to_ds`.
- Code diff details:
  - `python/sglang/srt/models/mistral_large_3_eagle.py` added +105/-0 (105 lines); hunks: -0,0 +1,105; symbols: MistralLarge3Model, __init__, forward, MistralLarge3ForCausalLMEagle
  - `python/sglang/srt/models/mistral_large_3.py` modified +0/-3 (3 lines); hunks: -72,9 +72,6 @@ def _iterable_remap_mistral_to_ds(; symbols: _iterable_remap_mistral_to_ds
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/mistral_large_3_eagle.py
@@ -0,0 +1,105 @@
+from typing import Optional
+import torch
+from torch import nn
+from transformers import PretrainedConfig
+from python.sglang.srt.layers.attention.nsa.utils import is_nsa_enable_prefill_cp
+from sglang.srt.distributed import get_pp_group
diff -- python/sglang/srt/models/mistral_large_3.py
@@ -72,9 +72,6 @@ def _iterable_remap_mistral_to_ds(
-            if name.endswith(".weight_scale") and ".experts." not in name:
-                name = re.sub(r"\.weight_scale$", ".weight_scale_inv", name)
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/mistral_large_3_eagle.py` added +105/-0; `python/sglang/srt/models/mistral_large_3.py` modified +0/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/configs/model_config.py`, `python/sglang/srt/layers/attention/trtllm_mla_backend.py`, `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_fp8.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #14921 - update mistral detector

- Link: https://github.com/sgl-project/sglang/pull/14921
- Status/date: merged / 2025-12-12
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/function_call/mistral_detector.py`; associated commits `fd1ebbb0d614`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +274/-34, 361 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "update mistral detector"; model line: Mistral Small 4; category: model implementation change; main diff: `python/sglang/srt/function_call/mistral_detector.py`; technical summary: Covers "update mistral detector"; the main implementation surface is `python/sglang/srt/function_call/mistral_detector.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/function_call/mistral_detector.py` modified +240/-34 (274 lines); hunks: -1,47 +1,49; -51,31 +53,235 @@ def detect_and_parse(self, text: str, tools: List[Tool]) ->...; symbols: MistralDetector, __init__, has_tool_call, detect_and_parse, touching `MistralDetector, __init__, has_tool_call`.
- Code diff details:
  - `python/sglang/srt/function_call/mistral_detector.py` modified +240/-34 (274 lines); hunks: -1,47 +1,49; -51,31 +53,235 @@ def detect_and_parse(self, text: str, tools: List[Tool]) ->...; symbols: MistralDetector, __init__, has_tool_call, detect_and_parse
- Key code excerpts:

```diff
diff -- python/sglang/srt/function_call/mistral_detector.py
@@ -1,47 +1,49 @@
-import re
-from typing import List
+from typing import Any, List, Optional, Tuple
+    ToolCallItem,
+from sglang.srt.function_call.utils import _is_complete_json
-    Detector for Mistral model function call format.
```

- Reviewed files:
  - runtime: `python/sglang/srt/function_call/mistral_detector.py` modified +240/-34
- Risk and verification: The diff ships test coverage in `test/registered/function_call/test_function_call_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #14485 - Mistral Large 3 NVFP4 support

- Link: https://github.com/sgl-project/sglang/pull/14485
- Status/date: merged / 2025-12-13
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mistral_large_3.py`, `python/sglang/srt/models/mistral_large_3_eagle.py`; associated commits `f6031adf0875`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 11 files, +502/-36, 707 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Mistral Large 3 NVFP4 support"; model line: Mistral Small 4; category: performance/backend optimization; main diff: `python/sglang/srt/models/mistral_large_3.py`, `python/sglang/srt/models/mistral_large_3_eagle.py`; technical summary: Covers "Mistral Large 3 NVFP4 support"; the main implementation surface is `python/sglang/srt/models/mistral_large_3.py`, `python/sglang/srt/models/mistral_large_3_eagle.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/mistral_large_3.py` modified +1/-1 (2 lines); hunks: -1,5 +1,5; `python/sglang/srt/models/mistral_large_3_eagle.py` modified +2/-0 (2 lines); hunks: -1,3 +1,5.
- Code diff details:
  - `python/sglang/srt/models/mistral_large_3.py` modified +1/-1 (2 lines); hunks: -1,5 +1,5
  - `python/sglang/srt/models/mistral_large_3_eagle.py` modified +2/-0 (2 lines); hunks: -1,3 +1,5
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/mistral_large_3.py
@@ -1,5 +1,5 @@
+# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/mistral_large_3.py
-# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
diff -- python/sglang/srt/models/mistral_large_3_eagle.py
@@ -1,3 +1,5 @@
+# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/mistral_large_3_eagle.py
+# SPDX-License-Identifier: Apache-2.0
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/mistral_large_3.py` modified +1/-1; `python/sglang/srt/models/mistral_large_3_eagle.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/quantization/compressed_tensors/compressed_tensors.py`, `python/sglang/srt/layers/quantization/compressed_tensors/compressed_tensors_moe.py`, `python/sglang/srt/layers/quantization/compressed_tensors/schemes/__init__.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #15049 - Mistral Large 3 NVFP4 TRTLLM MoE support

- Link: https://github.com/sgl-project/sglang/pull/15049
- Status/date: merged / 2025-12-18
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 7 files, +340/-151, 624 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Mistral Large 3 NVFP4 TRTLLM MoE support"; model line: Mistral Small 4; category: performance/backend optimization; main diff: `python/sglang/srt/layers/quantization/compressed_tensors/compressed_tensors_moe.py`, `python/sglang/srt/layers/quantization/utils.py`, `python/sglang/srt/layers/quantization/modelopt_quant.py`; technical summary: Covers "Mistral Large 3 NVFP4 TRTLLM MoE support"; the main implementation surface is `python/sglang/srt/layers/quantization/compressed_tensors/compressed_tensors_moe.py`, `python/sglang/srt/layers/quantization/utils.py`, `python/sglang/srt/layers/quantization/modelopt_quant.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/layers/quantization/compressed_tensors/compressed_tensors_moe.py` modified +193/-21 (214 lines); hunks: -11,10 +11,15; -29,10 +34,18; symbols: __init__, create_weights, process_weights_after_loading, touching `__init__, create_weights, process_weights_after_loading`; `python/sglang/srt/layers/quantization/utils.py` modified +140/-0 (140 lines); hunks: -592,3 +592,143 @@ def swizzle_blockscale(scale: torch.Tensor):; symbols: swizzle_blockscale, reorder_w1w3_to_w3w1, prepare_static_weights_for_trtllm_fp4_moe, touching `swizzle_blockscale, reorder_w1w3_to_w3w1, prepare_static_weights_for_trtllm_fp4_moe`; `python/sglang/srt/layers/quantization/modelopt_quant.py` modified +2/-125 (127 lines); hunks: -42,6 +42,7; -1398,130 +1399,6 @@ def create_weights(; symbols: create_weights, prepare_static_weights_for_kernel, process_weights_after_loading, _slice_scale, touching `create_weights, prepare_static_weights_for_kernel, process_weights_after_loading`; `python/sglang/srt/layers/moe/ep_moe/layer.py` modified +2/-1 (3 lines); hunks: -548,8 +548,9 @@ def get_moe_impl_class(quant_config: Optional[QuantizationCo...; symbols: get_moe_impl_class, touching `get_moe_impl_class`.
- Code diff details:
  - `python/sglang/srt/layers/quantization/compressed_tensors/compressed_tensors_moe.py` modified +193/-21 (214 lines); hunks: -11,10 +11,15; -29,10 +34,18; symbols: __init__, create_weights, process_weights_after_loading
  - `python/sglang/srt/layers/quantization/utils.py` modified +140/-0 (140 lines); hunks: -592,3 +592,143 @@ def swizzle_blockscale(scale: torch.Tensor):; symbols: swizzle_blockscale, reorder_w1w3_to_w3w1, prepare_static_weights_for_trtllm_fp4_moe
  - `python/sglang/srt/layers/quantization/modelopt_quant.py` modified +2/-125 (127 lines); hunks: -42,6 +42,7; -1398,130 +1399,6 @@ def create_weights(; symbols: create_weights, prepare_static_weights_for_kernel, process_weights_after_loading, _slice_scale
  - `python/sglang/srt/layers/moe/ep_moe/layer.py` modified +2/-1 (3 lines); hunks: -548,8 +548,9 @@ def get_moe_impl_class(quant_config: Optional[QuantizationCo...; symbols: get_moe_impl_class
  - `python/sglang/srt/layers/moe/fused_moe_triton/layer.py` modified +0/-1 (1 lines); hunks: -1093,7 +1093,6 @@ def forward(self, hidden_states: torch.Tensor, topk_output...; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/quantization/compressed_tensors/compressed_tensors_moe.py
@@ -11,10 +11,15 @@
-from sglang.srt.distributed import get_tensor_model_parallel_world_size
+from sglang.srt.distributed import get_tensor_model_parallel_world_size, get_tp_group
+from sglang.srt.distributed.device_communicators.pynccl_allocator import (
+    use_symmetric_memory,
+)
+from sglang.srt.layers.dp_attention import is_allocation_symmetric
diff -- python/sglang/srt/layers/quantization/utils.py
@@ -592,3 +592,143 @@ def swizzle_blockscale(scale: torch.Tensor):
+def reorder_w1w3_to_w3w1(
+    weight: torch.Tensor, scale: torch.Tensor, dim: int = -2
+) -> tuple[torch.Tensor, torch.Tensor]:
+    """Re-order the concatenated `[w1, w3]` tensors to `[w3, w1]`"""
+    size = weight.size(dim)
+    assert size % 2 == 0, f"Expected even size in dim {dim}, got {size}"
diff -- python/sglang/srt/layers/quantization/modelopt_quant.py
@@ -42,6 +42,7 @@
```

- Reviewed files:
  - runtime: `python/sglang/srt/layers/quantization/compressed_tensors/compressed_tensors_moe.py` modified +193/-21; `python/sglang/srt/layers/quantization/utils.py` modified +140/-0; `python/sglang/srt/layers/quantization/modelopt_quant.py` modified +2/-125; `python/sglang/srt/layers/moe/ep_moe/layer.py` modified +2/-1; `python/sglang/srt/layers/moe/fused_moe_triton/layer.py` modified +0/-1; `python/sglang/srt/server_args.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/moe/ep_moe/layer.py`, `python/sglang/srt/layers/moe/fused_moe_triton/layer.py`, `python/sglang/srt/layers/quantization/compressed_tensors/compressed_tensors_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #18065 - [Bugfix] Fix Mistral Large 3 NVFP4 TRTLLM MoE

- Link: https://github.com/sgl-project/sglang/pull/18065
- Status/date: merged / 2026-02-03
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/8-gpu-models/test_mistral_large3.py`; associated commits `99fab2ce673e`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +115/-111, 282 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Bugfix] Fix Mistral Large 3 NVFP4 TRTLLM MoE"; model line: Mistral Small 4; category: bug fix; main diff: `test/registered/8-gpu-models/test_mistral_large3.py`, `python/sglang/srt/layers/quantization/compressed_tensors/compressed_tensors_moe.py`; technical summary: Covers "[Bugfix] Fix Mistral Large 3 NVFP4 TRTLLM MoE"; the main implementation surface is `test/registered/8-gpu-models/test_mistral_large3.py`, `python/sglang/srt/layers/quantization/compressed_tensors/compressed_tensors_moe.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/8-gpu-models/test_mistral_large3.py` modified +21/-8 (29 lines); hunks: -9,19 +9,21; -56,22 +58,33 @@ def test_mistral_large3_all_variants(self):; symbols: TestMistralLarge3, for, test_mistral_large3_all_variants, touching `TestMistralLarge3, for, test_mistral_large3_all_variants`; `python/sglang/srt/layers/quantization/compressed_tensors/compressed_tensors_moe.py` modified +94/-103 (197 lines); hunks: -461,123 +461,114 @@ def apply(; symbols: apply, apply_with_router_logits, CompressedTensorsW8A8Fp8MoEMethod, touching `apply, apply_with_router_logits, CompressedTensorsW8A8Fp8MoEMethod`.
- Code diff details:
  - `test/registered/8-gpu-models/test_mistral_large3.py` modified +21/-8 (29 lines); hunks: -9,19 +9,21; -56,22 +58,33 @@ def test_mistral_large3_all_variants(self):; symbols: TestMistralLarge3, for, test_mistral_large3_all_variants
  - `python/sglang/srt/layers/quantization/compressed_tensors/compressed_tensors_moe.py` modified +94/-103 (197 lines); hunks: -461,123 +461,114 @@ def apply(; symbols: apply, apply_with_router_logits, CompressedTensorsW8A8Fp8MoEMethod
- Key code excerpts:

```diff
diff -- test/registered/8-gpu-models/test_mistral_large3.py
@@ -9,19 +9,21 @@
-register_cuda_ci(est_time=1800, suite="nightly-8-gpu-common", nightly=True)
+register_cuda_ci(est_time=3000, suite="nightly-8-gpu-common", nightly=True)
-MISTRAL_LARGE3_MODEL_PATH = "mistralai/Mistral-Large-3-675B-Instruct-2512"
+MISTRAL_LARGE3_FP8_MODEL_PATH = "mistralai/Mistral-Large-3-675B-Instruct-2512"
+MISTRAL_LARGE3_NVFP4_MODEL_PATH = "mistralai/Mistral-Large-3-675B-Instruct-2512-NVFP4"
-    Two variants:
diff -- python/sglang/srt/layers/quantization/compressed_tensors/compressed_tensors_moe.py
@@ -461,123 +461,114 @@ def apply(
-        from sglang.srt.layers.moe.cutlass_moe import cutlass_moe_fp4
-        topk_weights, topk_ids = topk_output.topk_weights, topk_output.topk_ids
-        output = cutlass_moe_fp4(
-            a=x,
-            a1_gscale=layer.w13_input_scale_quant,
-            w1_fp4=layer.w13_weight,
```

- Reviewed files:
  - tests: `test/registered/8-gpu-models/test_mistral_large3.py` modified +21/-8
  - runtime: `python/sglang/srt/layers/quantization/compressed_tensors/compressed_tensors_moe.py` modified +94/-103
- Risk and verification: The diff ships test coverage in `test/registered/8-gpu-models/test_mistral_large3.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #15422 - Flashinfer MOE FP8 support for Mistral Large 3.

- Link: https://github.com/sgl-project/sglang/pull/15422
- Status/date: merged / 2026-02-25
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/8-gpu-models/test_mistral_large3.py`; associated commits `350190487be4`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +60/-17, 143 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Flashinfer MOE FP8 support for Mistral Large 3."; model line: Mistral Small 4; category: performance/backend optimization; main diff: `test/registered/8-gpu-models/test_mistral_large3.py`, `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_fp8_moe.py`, `python/sglang/srt/layers/quantization/utils.py`; technical summary: Covers "Flashinfer MOE FP8 support for Mistral Large 3."; the main implementation surface is `test/registered/8-gpu-models/test_mistral_large3.py`, `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_fp8_moe.py`, `python/sglang/srt/layers/quantization/utils.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/8-gpu-models/test_mistral_large3.py` modified +2/-5 (7 lines); hunks: -46,6 +46,7 @@ def test_mistral_large3_all_variants(self):; -58,10 +59,6 @@ def test_mistral_large3_all_variants(self):; symbols: test_mistral_large3_all_variants, touching `test_mistral_large3_all_variants`; `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_fp8_moe.py` modified +52/-12 (64 lines); hunks: -8,13 +8,21; -43,6 +51,7 @@ class CompressedTensorsW8A8Fp8MoE(CompressedTensorsMoEScheme):; symbols: CompressedTensorsW8A8Fp8MoE, __init__, process_weights_after_loading, create_moe_runner, touching `CompressedTensorsW8A8Fp8MoE, __init__, process_weights_after_loading`; `python/sglang/srt/layers/quantization/utils.py` modified +6/-0 (6 lines); hunks: -594,6 +594,12 @@ def swizzle_blockscale(scale: torch.Tensor):; symbols: swizzle_blockscale, swap_w13_to_w31, reorder_w1w3_to_w3w1, touching `swizzle_blockscale, swap_w13_to_w31, reorder_w1w3_to_w3w1`.
- Code diff details:
  - `test/registered/8-gpu-models/test_mistral_large3.py` modified +2/-5 (7 lines); hunks: -46,6 +46,7 @@ def test_mistral_large3_all_variants(self):; -58,10 +59,6 @@ def test_mistral_large3_all_variants(self):; symbols: test_mistral_large3_all_variants
  - `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_fp8_moe.py` modified +52/-12 (64 lines); hunks: -8,13 +8,21; -43,6 +51,7 @@ class CompressedTensorsW8A8Fp8MoE(CompressedTensorsMoEScheme):; symbols: CompressedTensorsW8A8Fp8MoE, __init__, process_weights_after_loading, create_moe_runner
  - `python/sglang/srt/layers/quantization/utils.py` modified +6/-0 (6 lines); hunks: -594,6 +594,12 @@ def swizzle_blockscale(scale: torch.Tensor):; symbols: swizzle_blockscale, swap_w13_to_w31, reorder_w1w3_to_w3w1
- Key code excerpts:

```diff
diff -- test/registered/8-gpu-models/test_mistral_large3.py
@@ -46,6 +46,7 @@ def test_mistral_large3_all_variants(self):
+            "--moe-runner-backend=flashinfer_trtllm",
@@ -58,10 +59,6 @@ def test_mistral_large3_all_variants(self):
-        # TODO: add this to base args when FP8 TRTLLM moe is supported
-        nvfp4_args = [
-            "--moe-runner-backend=flashinfer_trtllm",
-        ]
diff -- python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_fp8_moe.py
@@ -8,13 +8,21 @@
+from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
+    FlashInferTrtllmFp8MoeQuantInfo,
+)
+from sglang.srt.layers.moe.utils import get_moe_runner_backend
-from sglang.srt.layers.quantization.utils import all_close_1d, per_tensor_dequantize
+from sglang.srt.layers.quantization.utils import (
diff -- python/sglang/srt/layers/quantization/utils.py
@@ -594,6 +594,12 @@ def swizzle_blockscale(scale: torch.Tensor):
```

- Reviewed files:
  - tests: `test/registered/8-gpu-models/test_mistral_large3.py` modified +2/-5
  - runtime: `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_fp8_moe.py` modified +52/-12; `python/sglang/srt/layers/quantization/utils.py` modified +6/-0
- Risk and verification: The diff ships test coverage in `test/registered/8-gpu-models/test_mistral_large3.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19402 - Fix nightly Mistral-Large-3 NVFP4 accuracy threshold

- Link: https://github.com/sgl-project/sglang/pull/19402
- Status/date: merged / 2026-02-26
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/8-gpu-models/test_mistral_large3.py`; associated commits `e14fd4accb43`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +1/-1, 9 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Fix nightly Mistral-Large-3 NVFP4 accuracy threshold"; model line: Mistral Small 4; category: bug fix; main diff: `test/registered/8-gpu-models/test_mistral_large3.py`; technical summary: Covers "Fix nightly Mistral-Large-3 NVFP4 accuracy threshold"; the main implementation surface is `test/registered/8-gpu-models/test_mistral_large3.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/8-gpu-models/test_mistral_large3.py` modified +1/-1 (2 lines); hunks: -88,7 +88,7 @@ def test_mistral_large3_all_variants(self):; symbols: test_mistral_large3_all_variants, touching `test_mistral_large3_all_variants`.
- Code diff details:
  - `test/registered/8-gpu-models/test_mistral_large3.py` modified +1/-1 (2 lines); hunks: -88,7 +88,7 @@ def test_mistral_large3_all_variants(self):; symbols: test_mistral_large3_all_variants
- Key code excerpts:

```diff
diff -- test/registered/8-gpu-models/test_mistral_large3.py
@@ -88,7 +88,7 @@ def test_mistral_large3_all_variants(self):
-            accuracy_params=AccuracyTestParams(dataset="gsm8k", baseline_accuracy=0.90),
+            accuracy_params=AccuracyTestParams(dataset="gsm8k", baseline_accuracy=0.85),
```

- Reviewed files:
  - tests: `test/registered/8-gpu-models/test_mistral_large3.py` modified +1/-1
- Risk and verification: The diff ships test coverage in `test/registered/8-gpu-models/test_mistral_large3.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20708 - Add Mistral Small 4 (Pixtral) support

- Link: https://github.com/sgl-project/sglang/pull/20708
- Status/date: merged / 2026-03-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/function_call/mistral_detector.py`, `python/sglang/srt/models/mistral_large_3_eagle.py`; associated commits `6b8a6545b231`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 18 files, +360/-124, 868 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Add Mistral Small 4 (Pixtral) support"; model line: Mistral Small 4; category: model support/runtime entry; main diff: `python/sglang/srt/function_call/mistral_detector.py`, `python/sglang/srt/models/mistral_large_3_eagle.py`; technical summary: Covers "Add Mistral Small 4 (Pixtral) support"; the main implementation surface is `python/sglang/srt/function_call/mistral_detector.py`, `python/sglang/srt/models/mistral_large_3_eagle.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/function_call/mistral_detector.py` modified +17/-9 (26 lines); hunks: -90,19 +90,27 @@ def detect_and_parse(self, text: str, tools: List[Tool]) ->...; symbols: detect_and_parse, parse_streaming_increment, touching `detect_and_parse, parse_streaming_increment`; `python/sglang/srt/models/mistral_large_3_eagle.py` modified +11/-3 (14 lines); hunks: -18,7 +18,10; -99,9 +102,14 @@ def __init__(; symbols: MistralLarge3Model, MistralLarge3EagleModel, __init__, touching `MistralLarge3Model, MistralLarge3EagleModel, __init__`.
- Code diff details:
  - `python/sglang/srt/function_call/mistral_detector.py` modified +17/-9 (26 lines); hunks: -90,19 +90,27 @@ def detect_and_parse(self, text: str, tools: List[Tool]) ->...; symbols: detect_and_parse, parse_streaming_increment
  - `python/sglang/srt/models/mistral_large_3_eagle.py` modified +11/-3 (14 lines); hunks: -18,7 +18,10; -99,9 +102,14 @@ def __init__(; symbols: MistralLarge3Model, MistralLarge3EagleModel, __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/function_call/mistral_detector.py
@@ -90,19 +90,27 @@ def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult
-        parsed = self._try_parse_compact_args_format(tool_part)
-        if not parsed:
+        # Loop to extract all consecutive compact tool calls.
+        all_calls: list = []
+        remaining = tool_part
+        while remaining:
diff -- python/sglang/srt/models/mistral_large_3_eagle.py
@@ -18,7 +18,10 @@
-class MistralLarge3Model(DeepseekV2Model):
+class MistralLarge3EagleModel(DeepseekV2Model):
+    """EAGLE draft model with an fc layer that fuses token embeddings and
+    target-model hidden states before passing through transformer layers."""
@@ -99,9 +102,14 @@ def __init__(
-        config.quant_config = quant_config
```

- Reviewed files:
  - runtime: `python/sglang/srt/function_call/mistral_detector.py` modified +17/-9; `python/sglang/srt/models/mistral_large_3_eagle.py` modified +11/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/configs/deepseek_ocr.py`, `python/sglang/srt/configs/deepseekvl2.py`, `python/sglang/srt/configs/janus_pro.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21620 - fix: Mistral Small 4 fails to start due to config/weight format mismatch

- Link: https://github.com/sgl-project/sglang/pull/21620
- Status/date: merged / 2026-03-30
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +59/-7, 83 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "fix: Mistral Small 4 fails to start due to config/weight format mismatch"; model line: Mistral Small 4; category: bug fix; main diff: `test/registered/models/test_ministral4_models.py`, `python/sglang/srt/server_args.py`; technical summary: Covers "fix: Mistral Small 4 fails to start due to config/weight format mismatch"; the main implementation surface is `test/registered/models/test_ministral4_models.py`, `python/sglang/srt/server_args.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/models/test_ministral4_models.py` added +32/-0 (32 lines); hunks: -0,0 +1,32; symbols: TestMistralSmall4TextOnly, TestMistralSmall4MMMU, touching `TestMistralSmall4TextOnly, TestMistralSmall4MMMU`; `python/sglang/srt/server_args.py` modified +27/-7 (34 lines); hunks: -3159,22 +3159,42 @@ def _handle_load_format(self):; symbols: _handle_load_format, _is_mistral_native_format, _check_format, touching `_handle_load_format, _is_mistral_native_format, _check_format`.
- Code diff details:
  - `test/registered/models/test_ministral4_models.py` added +32/-0 (32 lines); hunks: -0,0 +1,32; symbols: TestMistralSmall4TextOnly, TestMistralSmall4MMMU
  - `python/sglang/srt/server_args.py` modified +27/-7 (34 lines); hunks: -3159,22 +3159,42 @@ def _handle_load_format(self):; symbols: _handle_load_format, _is_mistral_native_format, _check_format
- Key code excerpts:

```diff
diff -- test/registered/models/test_ministral4_models.py
@@ -0,0 +1,32 @@
+import unittest
+from sglang.test.ci.ci_register import register_cuda_ci
+from sglang.test.kits.eval_accuracy_kit import GSM8KMixin
+from sglang.test.kits.mmmu_vlm_kit import MMMUMixin
+from sglang.test.server_fixtures.default_fixture import DefaultServerBase
+from sglang.test.server_fixtures.mmmu_fixture import MMMUServerBase
diff -- python/sglang/srt/server_args.py
@@ -3159,22 +3159,42 @@ def _handle_load_format(self):
-        Models like Mistral-7B-Instruct-v0.3 have BOTH params.json (native) and
-        config.json (HF standard). When both exist, prefer the HF format to avoid
-        parameter name mismatches between consolidated.safetensors (native names
-        like layers.0.attention.wk.weight) and HuggingFace model classes (names
-        like model.layers.0.self_attn.k_proj.weight).
+        When both params.json and config.json exist, default to HF format to
```

- Reviewed files:
  - tests: `test/registered/models/test_ministral4_models.py` added +32/-0
  - runtime: `python/sglang/srt/server_args.py` modified +27/-7
- Risk and verification: The diff ships test coverage in `test/registered/models/test_ministral4_models.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21399 - [CI] Add unit tests for function_call detectors (hermes, llama32, mistral)

- Link: https://github.com/sgl-project/sglang/pull/21399
- Status/date: merged / 2026-04-06
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/unit/function_call/test_mistral_detector.py`; associated commits `30f5b8760851`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +595/-0, 598 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[CI] Add unit tests for function_call detectors (hermes, llama32, mistral)"; model line: Mistral Small 4; category: docs/tests/CI; main diff: `test/registered/unit/function_call/test_mistral_detector.py`; technical summary: Covers "[CI] Add unit tests for function_call detectors (hermes, llama32, mistral)"; the main implementation surface is `test/registered/unit/function_call/test_mistral_detector.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/unit/function_call/test_mistral_detector.py` added +224/-0 (224 lines); hunks: -0,0 +1,224; symbols: TestMistralDetector, setUp, test_has_tool_call_json_array_format, test_has_tool_call_compact_format, touching `TestMistralDetector, setUp, test_has_tool_call_json_array_format`.
- Code diff details:
  - `test/registered/unit/function_call/test_mistral_detector.py` added +224/-0 (224 lines); hunks: -0,0 +1,224; symbols: TestMistralDetector, setUp, test_has_tool_call_json_array_format, test_has_tool_call_compact_format
- Key code excerpts:

```diff
diff -- test/registered/unit/function_call/test_mistral_detector.py
@@ -0,0 +1,224 @@
+"""Unit tests for MistralDetector — no server, no model loading."""
+import json
+from sglang.srt.entrypoints.openai.protocol import Function, Tool
+from sglang.srt.function_call.mistral_detector import MistralDetector
+from sglang.test.ci.ci_register import register_cpu_ci
+from sglang.test.test_utils import CustomTestCase
```

- Reviewed files:
  - tests: `test/registered/unit/function_call/test_mistral_detector.py` added +224/-0
- Risk and verification: The diff ships test coverage in `test/registered/unit/function_call/test_hermes_detector.py`, `test/registered/unit/function_call/test_llama32_detector.py`, `test/registered/unit/function_call/test_mistral_detector.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #25407 - Fix Mistral Large 3 nightly test

- Link: https://github.com/sgl-project/sglang/pull/25407
- Status/date: merged / 2026-05-16
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +2/-2, 13 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Fix Mistral Large 3 nightly test"; model line: Mistral Small 4; category: bug fix; main diff: `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4_moe.py`; technical summary: Covers "Fix Mistral Large 3 nightly test"; the main implementation surface is `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4_moe.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4_moe.py` modified +2/-2 (4 lines); hunks: -311,10 +311,10 @@ def apply_weights(; symbols: apply_weights, touching `apply_weights`.
- Code diff details:
  - `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4_moe.py` modified +2/-2 (4 lines); hunks: -311,10 +311,10 @@ def apply_weights(; symbols: apply_weights
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4_moe.py
@@ -311,10 +311,10 @@ def apply_weights(
-            # Quantize input hidden states using fp4_quantize
+            # global_scale must be shape [1] (strict in cute-dsl backend).
-                layer.w13_input_scale_quant,
+                layer.w13_input_scale_quant[:1],
```

- Reviewed files:
  - runtime: `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4_moe.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #24611 - Opt Mistral Large performace

- Link: https://github.com/sgl-project/sglang/pull/24611
- Status/date: merged / 2026-05-19
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +294/-1, 311 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Opt Mistral Large performace"; model line: Mistral Small 4; category: performance/backend optimization; main diff: `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=128,N=1024,device_name=NVIDIA_H100_80GB_HBM3,dtype=fp8_w8a8.json`, `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=128,N=1024,device_name=NVIDIA_H100_80GB_HBM3,dtype=fp8_w8a8_down.json`, `python/sglang/srt/server_args.py`; technical summary: Covers "Opt Mistral Large performace"; the main implementation surface is `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=128,N=1024,device_name=NVIDIA_H100_80GB_HBM3,dtype=fp8_w8a8.json`, `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=128,N=1024,device_name=NVIDIA_H100_80GB_HBM3,dtype=fp8_w8a8_down.json`, `python/sglang/srt/server_args.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=128,N=1024,device_name=NVIDIA_H100_80GB_HBM3,dtype=fp8_w8a8.json` added +146/-0 (146 lines); hunks: -0,0 +1,146; `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=128,N=1024,device_name=NVIDIA_H100_80GB_HBM3,dtype=fp8_w8a8_down.json` added +146/-0 (146 lines); hunks: -0,0 +1,146; `python/sglang/srt/server_args.py` modified +2/-1 (3 lines); hunks: -2404,7 +2404,7 @@ def _handle_model_specific_adjustments(self):; -2421,6 +2421,7 @@ def _handle_model_specific_adjustments(self):; symbols: _handle_model_specific_adjustments, touching `_handle_model_specific_adjustments`.
- Code diff details:
  - `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=128,N=1024,device_name=NVIDIA_H100_80GB_HBM3,dtype=fp8_w8a8.json` added +146/-0 (146 lines); hunks: -0,0 +1,146
  - `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=128,N=1024,device_name=NVIDIA_H100_80GB_HBM3,dtype=fp8_w8a8_down.json` added +146/-0 (146 lines); hunks: -0,0 +1,146
  - `python/sglang/srt/server_args.py` modified +2/-1 (3 lines); hunks: -2404,7 +2404,7 @@ def _handle_model_specific_adjustments(self):; -2421,6 +2421,7 @@ def _handle_model_specific_adjustments(self):; symbols: _handle_model_specific_adjustments
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=128,N=1024,device_name=NVIDIA_H100_80GB_HBM3,dtype=fp8_w8a8.json
@@ -0,0 +1,146 @@
+{
+    "1": {
+        "BLOCK_SIZE_M": 16,
+        "BLOCK_SIZE_N": 64,
+        "BLOCK_SIZE_K": 128,
+        "GROUP_SIZE_M": 1,
diff -- python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=128,N=1024,device_name=NVIDIA_H100_80GB_HBM3,dtype=fp8_w8a8_down.json
@@ -0,0 +1,146 @@
+{
+    "1": {
+        "BLOCK_SIZE_M": 16,
+        "BLOCK_SIZE_N": 64,
+        "BLOCK_SIZE_K": 128,
+        "GROUP_SIZE_M": 1,
diff -- python/sglang/srt/server_args.py
@@ -2404,7 +2404,7 @@ def _handle_model_specific_adjustments(self):
```

- Reviewed files:
  - runtime: `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=128,N=1024,device_name=NVIDIA_H100_80GB_HBM3,dtype=fp8_w8a8.json` added +146/-0; `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=128,N=1024,device_name=NVIDIA_H100_80GB_HBM3,dtype=fp8_w8a8_down.json` added +146/-0; `python/sglang/srt/server_args.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=128,N=1024,device_name=NVIDIA_H100_80GB_HBM3,dtype=fp8_w8a8.json`, `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=128,N=1024,device_name=NVIDIA_H100_80GB_HBM3,dtype=fp8_w8a8_down.json`, `python/sglang/srt/server_args.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #25821 - [Refactor] Rename NSA → DSA: user-facing aliases, file/class/import rename

- Link: https://github.com/sgl-project/sglang/pull/25821
- Status/date: merged / 2026-05-20
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 162 files, +11303/-10745, 15980 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Refactor] Rename NSA → DSA: user-facing aliases, file/class/import rename"; model line: Mistral Small 4; category: docs/tests/CI; main diff: `python/sglang/srt/layers/attention/nsa/tilelang_kernel.py`, `python/sglang/srt/layers/attention/dsa/tilelang_kernel.py`, `python/sglang/srt/layers/attention/nsa_backend.py`; technical summary: Covers "[Refactor] Rename NSA → DSA: user-facing aliases, file/class/import rename"; the main implementation surface is `python/sglang/srt/layers/attention/nsa/tilelang_kernel.py`, `python/sglang/srt/layers/attention/dsa/tilelang_kernel.py`, `python/sglang/srt/layers/attention/nsa_backend.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/layers/attention/nsa/tilelang_kernel.py` modified +8/-2587 (2595 lines); `python/sglang/srt/layers/attention/dsa/tilelang_kernel.py` added +2589/-0 (2589 lines); `python/sglang/srt/layers/attention/nsa_backend.py` modified +21/-2518 (2539 lines); `python/sglang/srt/layers/attention/dsa_backend.py` added +2528/-0 (2528 lines).
- Code diff details:
  - `python/sglang/srt/layers/attention/nsa/tilelang_kernel.py` modified +8/-2587 (2595 lines)
  - `python/sglang/srt/layers/attention/dsa/tilelang_kernel.py` added +2589/-0 (2589 lines)
  - `python/sglang/srt/layers/attention/nsa_backend.py` modified +21/-2518 (2539 lines)
  - `python/sglang/srt/layers/attention/dsa_backend.py` added +2528/-0 (2528 lines)
  - `python/sglang/srt/layers/attention/nsa/nsa_indexer.py` modified +8/-1744 (1752 lines); hunks: -1,1746 +1,10; symbols: BaseIndexerMetadata, get_seqlens_int32, get_page_table_64, get_page_table_1
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/attention/nsa/nsa_indexer.py
@@ -1,1746 +1,10 @@
-from __future__ import annotations
+# [Deprecated] Re-export shim for backward compatibility. Use dsa.dsa_indexer instead.
+import warnings
-import contextlib
-import logging
-from abc import ABC, abstractmethod
diff -- python/sglang/srt/layers/attention/dsa/dsa_indexer.py
@@ -0,0 +1,1746 @@
+from __future__ import annotations
+import contextlib
+import logging
+from abc import ABC, abstractmethod
+from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union
+import torch
diff -- python/sglang/srt/layers/attention/nsa/index_buf_accessor.py
@@ -1,814 +1,10 @@
```

- Reviewed files:
  - runtime: `python/sglang/srt/layers/attention/nsa/tilelang_kernel.py` modified +8/-2587; `python/sglang/srt/layers/attention/dsa/tilelang_kernel.py` added +2589/-0; `python/sglang/srt/layers/attention/nsa_backend.py` modified +21/-2518; `python/sglang/srt/layers/attention/dsa_backend.py` added +2528/-0; `python/sglang/srt/layers/attention/nsa/nsa_indexer.py` modified +8/-1744; `python/sglang/srt/layers/attention/dsa/dsa_indexer.py` added +1746/-0
- Risk and verification: The diff ships test coverage in `python/sglang/jit_kernel/tests/test_fused_metadata_copy.py`, `python/sglang/jit_kernel/tests/test_fused_store_index_cache.py`, `python/sglang/jit_kernel/tests/test_set_mla_kv_buffer.py`, `python/sglang/test/nightly_utils.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #25831 - [Test] Stage-a sanity kits; consolidate core/ + models_e2e/ tests

- Link: https://github.com/sgl-project/sglang/pull/25831
- Status/date: merged / 2026-05-20
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 36 files, +572/-639, 1504 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Test] Stage-a sanity kits; consolidate core/ + models_e2e/ tests"; model line: Mistral Small 4; category: docs/tests/CI; main diff: `test/manual/models/test_nvidia_nemotron_3_nano_archived.py`, `python/sglang/test/kits/server_sanity_kit.py`, `python/sglang/test/kits/basic_scheduler_stress_kit.py`; technical summary: Covers "[Test] Stage-a sanity kits; consolidate core/ + models_e2e/ tests"; the main implementation surface is `test/manual/models/test_nvidia_nemotron_3_nano_archived.py`, `python/sglang/test/kits/server_sanity_kit.py`, `python/sglang/test/kits/basic_scheduler_stress_kit.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/manual/models/test_nvidia_nemotron_3_nano_archived.py` modified +1/-1 (2 lines); hunks: -1,4 +1,4; `python/sglang/test/kits/server_sanity_kit.py` removed +0/-228 (228 lines); hunks: -1,228 +0,0; symbols: ServerSanityMixin, _sanity_generate, test_health, test_health_generate, touching `ServerSanityMixin, _sanity_generate, test_health`; `python/sglang/test/kits/basic_scheduler_stress_kit.py` added +135/-0 (135 lines); hunks: -0,0 +1,135; symbols: BasicSchedulerStressMixin, _stress_generate, test_streaming_response, test_concurrent_requests, touching `BasicSchedulerStressMixin, _stress_generate, test_streaming_response`; `python/sglang/test/kits/basic_decode_correctness_kit.py` added +114/-0 (114 lines); hunks: -0,0 +1,114; symbols: BasicDecodeCorrectnessMixin, _decode_generate, test_capital_france, test_basic_math, touching `BasicDecodeCorrectnessMixin, _decode_generate, test_capital_france`.
- Code diff details:
  - `test/manual/models/test_nvidia_nemotron_3_nano_archived.py` modified +1/-1 (2 lines); hunks: -1,4 +1,4
  - `python/sglang/test/kits/server_sanity_kit.py` removed +0/-228 (228 lines); hunks: -1,228 +0,0; symbols: ServerSanityMixin, _sanity_generate, test_health, test_health_generate
  - `python/sglang/test/kits/basic_scheduler_stress_kit.py` added +135/-0 (135 lines); hunks: -0,0 +1,135; symbols: BasicSchedulerStressMixin, _stress_generate, test_streaming_response, test_concurrent_requests
  - `python/sglang/test/kits/basic_decode_correctness_kit.py` added +114/-0 (114 lines); hunks: -0,0 +1,114; symbols: BasicDecodeCorrectnessMixin, _decode_generate, test_capital_france, test_basic_math
  - `test/registered/language/test_srt_backend.py` removed +0/-94 (94 lines); hunks: -1,94 +0,0; symbols: TestSRTBackend, setUpClass, tearDownClass, test_few_shot_qa
- Key code excerpts:

```diff
diff -- test/manual/models/test_nvidia_nemotron_3_nano_archived.py
@@ -1,4 +1,4 @@
-"""Archived test classes split out of test/registered/models/test_nvidia_nemotron_3_nano.py.
+"""Archived test classes split out of test/registered/models_e2e/test_nvidia_nemotron_3_nano.py.
diff -- python/sglang/test/kits/server_sanity_kit.py
@@ -1,228 +0,0 @@
-"""Black-box server sanity prompts: cheap checks that catch silent
-correctness regressions (gibberish / repetition collapse / encoding),
-streaming/concurrent path bugs, and endpoint health.
-Mix into any ``CustomTestCase`` subclass that exposes ``self.base_url``
-and ``self.process``. Each test is independent and fast (≤ 5 s after
-warmup); the whole kit completes in < 1 min."""
diff -- python/sglang/test/kits/basic_scheduler_stress_kit.py
@@ -0,0 +1,135 @@
+"""Basic scheduler / cache / streaming stress sanity kit.
+Probes that catch bugs which only fire under multi-request or large-
+prompt conditions: scheduler hangs, radix prefix-cache cross-
+contamination, chunked-prefill multi-chunk kernel crashes, and SSE
```

- Reviewed files:
  - tests: `test/manual/models/test_nvidia_nemotron_3_nano_archived.py` modified +1/-1; `python/sglang/test/kits/server_sanity_kit.py` removed +0/-228; `python/sglang/test/kits/basic_scheduler_stress_kit.py` added +135/-0; `python/sglang/test/kits/basic_decode_correctness_kit.py` added +114/-0; `test/registered/language/test_srt_backend.py` removed +0/-94; `test/registered/core/test_engine_child_pids.py` modified +40/-51
- Risk and verification: The diff ships test coverage in `python/sglang/test/kits/basic_api_contract_kit.py`, `python/sglang/test/kits/basic_decode_correctness_kit.py`, `python/sglang/test/kits/basic_scheduler_stress_kit.py`, `python/sglang/test/kits/server_sanity_kit.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23292 - [CP] 1/N: Support MLA Prefill Context Parallel

- Link: https://github.com/sgl-project/sglang/pull/23292
- Status/date: merged / 2026-05-23
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 21 files, +900/-161, 1566 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[CP] 1/N: Support MLA Prefill Context Parallel"; model line: Mistral Small 4; category: performance/backend optimization; main diff: `python/sglang/srt/layers/attention/flashattention_backend.py`, `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/layers/utils/cp_utils.py`; technical summary: Covers "[CP] 1/N: Support MLA Prefill Context Parallel"; the main implementation surface is `python/sglang/srt/layers/attention/flashattention_backend.py`, `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/layers/utils/cp_utils.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/layers/attention/flashattention_backend.py` modified +128/-56 (184 lines); hunks: -508,6 +508,25 @@ def init_forward_metadata(self, forward_batch: ForwardBatch):; -627,36 +646,43 @@ def forward_extend(; symbols: init_forward_metadata, forward_extend, _fa_cp_attn, _mla_cp_attn, touching `init_forward_metadata, forward_extend, _fa_cp_attn`; `python/sglang/srt/models/deepseek_v2.py` modified +73/-14 (87 lines); hunks: -123,9 +123,12; -339,6 +342,8 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`; `python/sglang/srt/layers/utils/cp_utils.py` modified +36/-19 (55 lines); hunks: -51,19 +51,41 @@ def is_prefill_cp_in_seq_split():; -395,6 +417,7 @@ def prepare_context_parallel_metadata(; symbols: is_prefill_cp_in_seq_split, is_mla_prefill_cp_enabled, mla_use_prefill_cp, can_cp_split, touching `is_prefill_cp_in_seq_split, is_mla_prefill_cp_enabled, mla_use_prefill_cp`; `python/sglang/srt/models/deepseek_nextn.py` modified +31/-8 (39 lines); hunks: -43,9 +43,12; -136,6 +139,14 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `python/sglang/srt/layers/attention/flashattention_backend.py` modified +128/-56 (184 lines); hunks: -508,6 +508,25 @@ def init_forward_metadata(self, forward_batch: ForwardBatch):; -627,36 +646,43 @@ def forward_extend(; symbols: init_forward_metadata, forward_extend, _fa_cp_attn, _mla_cp_attn
  - `python/sglang/srt/models/deepseek_v2.py` modified +73/-14 (87 lines); hunks: -123,9 +123,12; -339,6 +342,8 @@ def __init__(; symbols: __init__, forward
  - `python/sglang/srt/layers/utils/cp_utils.py` modified +36/-19 (55 lines); hunks: -51,19 +51,41 @@ def is_prefill_cp_in_seq_split():; -395,6 +417,7 @@ def prepare_context_parallel_metadata(; symbols: is_prefill_cp_in_seq_split, is_mla_prefill_cp_enabled, mla_use_prefill_cp, can_cp_split
  - `python/sglang/srt/models/deepseek_nextn.py` modified +31/-8 (39 lines); hunks: -43,9 +43,12; -136,6 +139,14 @@ def __init__(; symbols: __init__, forward
  - `python/sglang/srt/model_executor/cuda_graph_runner.py` modified +14/-3 (17 lines); hunks: -56,6 +56,7; -567,7 +568,15 @@ def __init__(; symbols: __init__, capture_one_batch_size, replay_prepare
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/attention/flashattention_backend.py
@@ -508,6 +508,25 @@ def init_forward_metadata(self, forward_batch: ForwardBatch):
+            # MLA/MHA CP: prepare_mlp_sync_batch pads extend tokens up to
+            # lcm(attn_tp_size, attn_cp_size), so cache_seqlens_cp can exceed
+            # seq_lens_cpu.max(). Widen page_table by the pad delta to keep
+            # FA3's causal reads in-bounds; widened columns index KV slot 0
+            # (req_to_token is zero-init) and outputs for padding queries are
+            # discarded downstream.
diff -- python/sglang/srt/models/deepseek_v2.py
@@ -123,9 +123,12 @@
+    can_cp_split,
+    is_prefill_context_parallel_enabled,
+    mla_use_prefill_cp,
@@ -339,6 +342,8 @@ def __init__(
+        dsa_enable_prefill_cp: bool = False,
+        mla_enable_prefill_cp: bool = False,
diff -- python/sglang/srt/layers/utils/cp_utils.py
@@ -51,19 +51,41 @@ def is_prefill_cp_in_seq_split():
```

- Reviewed files:
  - runtime: `python/sglang/srt/layers/attention/flashattention_backend.py` modified +128/-56; `python/sglang/srt/models/deepseek_v2.py` modified +73/-14; `python/sglang/srt/layers/utils/cp_utils.py` modified +36/-19; `python/sglang/srt/models/deepseek_nextn.py` modified +31/-8; `python/sglang/srt/model_executor/cuda_graph_runner.py` modified +14/-3; `python/sglang/srt/layers/communicator.py` modified +10/-4
- Risk and verification: The diff ships test coverage in `test/registered/cp/test_deepseek_v3_cp_single_node.py`, `test/registered/cp/test_deepseek_v4_flash_fp4_b200_cp.py`, `test/registered/cp/test_qwen3_30b.py`, `test/registered/kernels/test_cp_prefix_len_fa3_parity.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #28697 - [docs] Add B300 cookbook deployment options

- Link: https://github.com/sgl-project/sglang/pull/28697
- Status/date: merged / 2026-06-19
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 27 files, +503/-69, 1291 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[docs] Add B300 cookbook deployment options"; model line: Mistral Small 4; category: performance/backend optimization; main diff: `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx`, `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx`; technical summary: Covers "[docs] Add B300 cookbook deployment options"; the main implementation surface is `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx`, `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx` added +167/-0 (167 lines); hunks: -0,0 +1,167; `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx` modified +68/-2 (70 lines); hunks: -9,6 +9,11 @@ const lookupData = {; -182,6 +187,66 @@ const lookupData = {; `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx` modified +40/-16 (56 lines); hunks: -4,6 +4,7 @@ export const GLM5Deployment = () => {; -13,6 +14,7 @@ export const GLM5Deployment = () => {; `docs_new/src/snippets/autoregressive/deepseek-v32-deployment.jsx` modified +29/-10 (39 lines); hunks: -3,7 +3,7 @@ export const DeepSeekV32Deployment = () => {; -12,6 +12,7 @@ export const DeepSeekV32Deployment = () => {.
- Code diff details:
  - `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx` added +167/-0 (167 lines); hunks: -0,0 +1,167
  - `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx` modified +68/-2 (70 lines); hunks: -9,6 +9,11 @@ const lookupData = {; -182,6 +187,66 @@ const lookupData = {
  - `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx` modified +40/-16 (56 lines); hunks: -4,6 +4,7 @@ export const GLM5Deployment = () => {; -13,6 +14,7 @@ export const GLM5Deployment = () => {
  - `docs_new/src/snippets/autoregressive/deepseek-v32-deployment.jsx` modified +29/-10 (39 lines); hunks: -3,7 +3,7 @@ export const DeepSeekV32Deployment = () => {; -12,6 +12,7 @@ export const DeepSeekV32Deployment = () => {
  - `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +23/-15 (38 lines); hunks: -8,19 +8,19 @@ export const Qwen35Deployment = () => {; -149,7 +149,7 @@ export const Qwen35Deployment = () => {
- Key code excerpts:

```diff
diff -- docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx
@@ -0,0 +1,167 @@
+export const InternS1Deployment = () => {
+  const options = {
+    hardware: {
+      name: 'hardware',
+      title: 'Hardware Platform',
+      items: [
diff -- docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx
@@ -9,6 +9,11 @@ const lookupData = {
+      {
+        "id": "b300",
+        "label": "B300",
+        "default": false
+      },
@@ -182,6 +187,66 @@ const lookupData = {
diff -- docs_new/src/snippets/autoregressive/glm-5-deployment.jsx
@@ -4,6 +4,7 @@ export const GLM5Deployment = () => {
```

- Reviewed files:
  - docs: `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx` added +167/-0; `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx` modified +68/-2; `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx` modified +40/-16; `docs_new/src/snippets/autoregressive/deepseek-v32-deployment.jsx` modified +29/-10; `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +23/-15; `docs_new/cookbook/autoregressive/InternLM/Intern-S1.mdx` modified +16/-13
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/InternLM/Intern-S1.mdx`, `docs_new/src/snippets/autoregressive/deepseek-math-v2-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #29111 - [Bugfix] Fix Ministral3 init argument forwarding

- Link: https://github.com/sgl-project/sglang/pull/29111
- Status/date: merged / 2026-06-25
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/ministral3.py`; associated commits `ddda4f90288b`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +37/-17, 99 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Bugfix] Fix Ministral3 init argument forwarding"; model line: Mistral Small 4; category: bug fix; main diff: `python/sglang/srt/models/ministral3.py`; technical summary: Covers "[Bugfix] Fix Ministral3 init argument forwarding"; the main implementation surface is `python/sglang/srt/models/ministral3.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/ministral3.py` modified +37/-17 (54 lines); hunks: -31,6 +31,7 @@ def __init__(; -40,18 +41,19 @@ def __init__(; symbols: __init__, forward, Ministral3DecoderLayer, touching `__init__, forward, Ministral3DecoderLayer`.
- Code diff details:
  - `python/sglang/srt/models/ministral3.py` modified +37/-17 (54 lines); hunks: -31,6 +31,7 @@ def __init__(; -40,18 +41,19 @@ def __init__(; symbols: __init__, forward, Ministral3DecoderLayer
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/ministral3.py
@@ -31,6 +31,7 @@ def __init__(
+        start_layer: int = 0,
@@ -40,18 +41,19 @@ def __init__(
-            config,
-            hidden_size,
-            num_heads,
-            num_kv_heads,
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/ministral3.py` modified +37/-17
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/ministral3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #30396 - Fix garbage output for bare-tekken Mistral checkpoints (e.g. Leanstral)

- Link: https://github.com/sgl-project/sglang/pull/30396
- Status/date: merged / 2026-07-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/utils/hf_transformers/mistral_utils.py`; associated commits `7132af28de0b`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 4 files, +138/-12, 190 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Fix garbage output for bare-tekken Mistral checkpoints (e.g. Leanstral)"; model line: Mistral Small 4; category: bug fix; main diff: `python/sglang/srt/utils/hf_transformers/mistral_utils.py`; technical summary: Covers "Fix garbage output for bare-tekken Mistral checkpoints (e.g. Leanstral)"; the main implementation surface is `python/sglang/srt/utils/hf_transformers/mistral_utils.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/utils/hf_transformers/mistral_utils.py` modified +34/-1 (35 lines); hunks: -11,7 +11,12; -430,6 +435,34 @@ def wrap_as_pixtral(processor, config):; symbols: adapt_config_dict, wrap_as_pixtral, is_bare_tekken_checkpoint, retry_without_mistral_common_kwargs, touching `adapt_config_dict, wrap_as_pixtral, is_bare_tekken_checkpoint`.
- Code diff details:
  - `python/sglang/srt/utils/hf_transformers/mistral_utils.py` modified +34/-1 (35 lines); hunks: -11,7 +11,12; -430,6 +435,34 @@ def wrap_as_pixtral(processor, config):; symbols: adapt_config_dict, wrap_as_pixtral, is_bare_tekken_checkpoint, retry_without_mistral_common_kwargs
- Key code excerpts:

```diff
diff -- python/sglang/srt/utils/hf_transformers/mistral_utils.py
@@ -11,7 +11,12 @@
-from .common import _ensure_sub_configs, download_from_hf
+from .common import (
+    _cached_file_exists,
+    _ensure_sub_configs,
+    _remote_file_exists,
+    download_from_hf,
```

- Reviewed files:
  - runtime: `python/sglang/srt/utils/hf_transformers/mistral_utils.py` modified +34/-1
- Risk and verification: The diff ships test coverage in `test/registered/unit/tokenizer/test_tekken_tokenizer_routing.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #31507 - [Docs] Mistral Medium 3.5 cookbook: replace stale day-0 dev images with latest

- Link: https://github.com/sgl-project/sglang/pull/31507
- Status/date: merged / 2026-07-17
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +1/-8, 16 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Docs] Mistral Medium 3.5 cookbook: replace stale day-0 dev images with latest"; model line: Mistral Small 4; category: docs/tests/CI; main diff: `docs_new/cookbook/autoregressive/Mistral/Mistral-Medium-3.5.mdx`; technical summary: Covers "[Docs] Mistral Medium 3.5 cookbook: replace stale day-0 dev images with latest"; the main implementation surface is `docs_new/cookbook/autoregressive/Mistral/Mistral-Medium-3.5.mdx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/cookbook/autoregressive/Mistral/Mistral-Medium-3.5.mdx` modified +1/-8 (9 lines); hunks: -41,14 +41,7 @@ The HuggingFace repo ships both the mistral native layout (`p....
- Code diff details:
  - `docs_new/cookbook/autoregressive/Mistral/Mistral-Medium-3.5.mdx` modified +1/-8 (9 lines); hunks: -41,14 +41,7 @@ The HuggingFace repo ships both the mistral native layout (`p...
- Key code excerpts:

```diff
diff -- docs_new/cookbook/autoregressive/Mistral/Mistral-Medium-3.5.mdx
@@ -41,14 +41,7 @@ The HuggingFace repo ships both the mistral native layout (`params.json` + `cons
-**Docker Images by Hardware:**
-| Hardware | Docker Image |
-| --- | --- |
-| H100 / H200 (Hopper, CUDA 12.9) | `lmsysorg/sglang:dev-mistral-medium-3.5` |
-| B200 / B300 (Blackwell, CUDA 13.0) | `lmsysorg/sglang:dev-cu13-mistral-medium-3.5` |
-> Day-0 support for Mistral Medium 3.5 is not yet in `lmsysorg/sglang:latest` — pull one of the tags above (matching your GPU's CUDA driver) until the changes propagate to the nex
```

- Reviewed files:
  - docs: `docs_new/cookbook/autoregressive/Mistral/Mistral-Medium-3.5.mdx` modified +1/-8
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/Mistral/Mistral-Medium-3.5.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #33785 - Fix Mistral-Large-3 EAGLE draft skipping DeepseekV2Model.__init__

- Link: https://github.com/sgl-project/sglang/pull/33785
- Status/date: merged / 2026-08-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mistral_large_3_eagle.py`, `test/registered/8-gpu-models/test_mistral_large3.py`; associated commits `dd7e4c91e2e1`
- Diff scope read: GitHub Pull Request files API returned 2 files, +25/-54, 118 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Fix Mistral-Large-3 EAGLE draft skipping DeepseekV2Model.__init__"; model line: Mistral Small 4; category: bug fix; main diff: `python/sglang/srt/models/mistral_large_3_eagle.py`, `test/registered/8-gpu-models/test_mistral_large3.py`; technical summary: Covers "Fix Mistral-Large-3 EAGLE draft skipping DeepseekV2Model.__init__"; the main implementation surface is `python/sglang/srt/models/mistral_large_3_eagle.py`, `test/registered/8-gpu-models/test_mistral_large3.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/mistral_large_3_eagle.py` modified +6/-46 (52 lines); hunks: -4,19 +4,12; -31,50 +24,17 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`; `test/registered/8-gpu-models/test_mistral_large3.py` modified +19/-8 (27 lines); hunks: -1,6 +1,7; -84,14 +85,24 @@ def test_mistral_large3_all_variants(self):; symbols: test_mistral_large3_all_variants, touching `test_mistral_large3_all_variants`.
- Code diff details:
  - `python/sglang/srt/models/mistral_large_3_eagle.py` modified +6/-46 (52 lines); hunks: -4,19 +4,12; -31,50 +24,17 @@ def __init__(; symbols: __init__, forward
  - `test/registered/8-gpu-models/test_mistral_large3.py` modified +19/-8 (27 lines); hunks: -1,6 +1,7; -84,14 +85,24 @@ def test_mistral_large3_all_variants(self):; symbols: test_mistral_large3_all_variants
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/mistral_large_3_eagle.py
@@ -4,19 +4,12 @@
-from torch import nn
-from sglang.srt.configs.model_config import is_deepseek_dsa
-from sglang.srt.distributed import get_pp_group
-from sglang.srt.layers.attention.dsa.utils import is_dsa_enable_prefill_cp
-from sglang.srt.layers.layernorm import RMSNorm
-from sglang.srt.layers.utils.cp_utils import is_prefill_context_parallel_enabled
diff -- test/registered/8-gpu-models/test_mistral_large3.py
@@ -1,6 +1,7 @@
+from sglang.srt.environ import envs
@@ -84,14 +85,24 @@ def test_mistral_large3_all_variants(self):
-        run_combined_tests(
-            models=variants,
-            test_name="Mistral-Large-3",
-            accuracy_params=AccuracyTestParams(dataset="gsm8k", baseline_accuracy=0.85),
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/mistral_large_3_eagle.py` modified +6/-46
  - tests: `test/registered/8-gpu-models/test_mistral_large3.py` modified +19/-8
- Risk and verification: The diff ships test coverage in `test/registered/8-gpu-models/test_mistral_large3.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #35215 - [Constrained] Support MistralCommon tokenizers in the XGrammar backend

- Link: https://github.com/sgl-project/sglang/pull/35215
- Status/date: merged / 2026-08-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/utils/hf_transformers/mistral_utils.py`, `test/registered/unit/constrained/test_mistral_common_xgrammar.py`; associated commits `3391ab3712bb`
- Diff scope read: GitHub Pull Request files API returned 3 files, +168/-1, 189 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Constrained] Support MistralCommon tokenizers in the XGrammar backend"; model line: Mistral Small 4; category: docs/tests/CI; main diff: `test/registered/unit/constrained/test_mistral_common_xgrammar.py`, `python/sglang/srt/utils/hf_transformers/mistral_utils.py`; technical summary: Covers "[Constrained] Support MistralCommon tokenizers in the XGrammar backend"; the main implementation surface is `test/registered/unit/constrained/test_mistral_common_xgrammar.py`, `python/sglang/srt/utils/hf_transformers/mistral_utils.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/unit/constrained/test_mistral_common_xgrammar.py` added +112/-0 (112 lines); hunks: -0,0 +1,112; symbols: _StubTekkenizer, __init__, id_to_piece, id_to_byte_piece, touching `_StubTekkenizer, __init__, id_to_piece`; `python/sglang/srt/utils/hf_transformers/mistral_utils.py` modified +43/-0 (43 lines); hunks: -634,4 +634,47 @@ def _safe_apply_chat_template(messages, **kwargs):; symbols: _safe_apply_chat_template, init_xgrammar, touching `_safe_apply_chat_template, init_xgrammar`.
- Code diff details:
  - `test/registered/unit/constrained/test_mistral_common_xgrammar.py` added +112/-0 (112 lines); hunks: -0,0 +1,112; symbols: _StubTekkenizer, __init__, id_to_piece, id_to_byte_piece
  - `python/sglang/srt/utils/hf_transformers/mistral_utils.py` modified +43/-0 (43 lines); hunks: -634,4 +634,47 @@ def _safe_apply_chat_template(messages, **kwargs):; symbols: _safe_apply_chat_template, init_xgrammar
- Key code excerpts:

```diff
diff -- test/registered/unit/constrained/test_mistral_common_xgrammar.py
@@ -0,0 +1,112 @@
+import sys
+import pytest
+from sglang.srt.utils.hf_transformers.mistral_utils import (
+    patch_mistral_common_tokenizer,
+)
+from sglang.test.ci.ci_register import register_cpu_ci
diff -- python/sglang/srt/utils/hf_transformers/mistral_utils.py
@@ -634,4 +634,47 @@ def _safe_apply_chat_template(messages, **kwargs):
+    def init_xgrammar():
+        from xgrammar import TokenizerInfo
+        tekken = getattr(
+            getattr(tokenizer.tokenizer, "instruct_tokenizer", None), "tokenizer", None
+        )
+        if tekken is None or not hasattr(tekken, "id_to_byte_piece"):
```

- Reviewed files:
  - tests: `test/registered/unit/constrained/test_mistral_common_xgrammar.py` added +112/-0
  - runtime: `python/sglang/srt/utils/hf_transformers/mistral_utils.py` modified +43/-0
- Risk and verification: The diff ships test coverage in `test/registered/unit/constrained/test_mistral_common_xgrammar.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #35915 - [OpenAI] Drop empty assistant turns for mistral_common tokenizers

- Link: https://github.com/sgl-project/sglang/pull/35915
- Status/date: merged / 2026-08-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/utils/hf_transformers/mistral_utils.py`, `test/registered/unit/tokenizer/test_mistral_empty_assistant.py`; associated commits `0c1e9bda5773`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +125/-0, 136 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/tokenizer/test_mistral_empty_assistant.py` added +86/-0 (86 lines); hunks: -0,0 +1,86; symbols: _user, _assistant, _MistralCommonStub, name, touching `_user, _assistant, _MistralCommonStub`; `python/sglang/srt/utils/hf_transformers/mistral_utils.py` modified +39/-0 (39 lines); hunks: -628,9 +628,48 @@ def _adapt_placeholder_messages_for_mistral_common(messages):; symbols: _adapt_placeholder_messages_for_mistral_common, _assistant_content_is_empty, _drop_empty_assistant_messages, _safe_apply_chat_template, touching `_adapt_placeholder_messages_for_mistral_common, _assistant_content_is_empty, _drop_empty_assistant_messages`.
- Code diff details:
  - `test/registered/unit/tokenizer/test_mistral_empty_assistant.py` added +86/-0 (86 lines); hunks: -0,0 +1,86; symbols: _user, _assistant, _MistralCommonStub, name
  - `python/sglang/srt/utils/hf_transformers/mistral_utils.py` modified +39/-0 (39 lines); hunks: -628,9 +628,48 @@ def _adapt_placeholder_messages_for_mistral_common(messages):; symbols: _adapt_placeholder_messages_for_mistral_common, _assistant_content_is_empty, _drop_empty_assistant_messages, _safe_apply_chat_template
- Key code excerpts:

```diff
diff -- test/registered/unit/tokenizer/test_mistral_empty_assistant.py
@@ -0,0 +1,86 @@
+import unittest
+from sglang.srt.utils.hf_transformers.mistral_utils import (
+    patch_mistral_common_tokenizer,
+)
+from sglang.test.ci.ci_register import register_cpu_ci
+register_cpu_ci(est_time=3, suite="base-a-test-cpu")
diff -- python/sglang/srt/utils/hf_transformers/mistral_utils.py
@@ -628,9 +628,48 @@ def _adapt_placeholder_messages_for_mistral_common(messages):
+    def _assistant_content_is_empty(content):
+        if content is None:
+            return True
+        if isinstance(content, str):
+            return not content.strip()
+        if isinstance(content, list):
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/tokenizer/test_mistral_empty_assistant.py` added +86/-0
  - runtime: `python/sglang/srt/utils/hf_transformers/mistral_utils.py` modified +39/-0
- Risk and verification: The diff ships test coverage in `test/registered/unit/tokenizer/test_mistral_empty_assistant.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #39185 - Fix Mistral3 retaining every vision-tower layer to read one

- Link: https://github.com/sgl-project/sglang/pull/39185
- Status/date: merged / 2026-09-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mistral.py`, `test/registered/unit/models/test_mistral3_vision_feature.py`; associated commits `2394b231c226`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +133/-12, 168 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_mistral3_vision_feature.py` added +109/-0 (109 lines); hunks: -0,0 +1,109; symbols: RecordingTower, __init__, __call__, _model, touching `RecordingTower, __init__, __call__`; `python/sglang/srt/models/mistral.py` modified +12/-6 (18 lines); hunks: -115,16 +115,22 @@ def get_image_feature(self, items: List[MultimodalDataItem...; symbols: get_image_feature, touching `get_image_feature`.
- Code diff details:
  - `test/registered/unit/models/test_mistral3_vision_feature.py` added +109/-0 (109 lines); hunks: -0,0 +1,109; symbols: RecordingTower, __init__, __call__, _model
  - `python/sglang/srt/models/mistral.py` modified +12/-6 (18 lines); hunks: -115,16 +115,22 @@ def get_image_feature(self, items: List[MultimodalDataItem...; symbols: get_image_feature
- Key code excerpts:

```diff
diff -- test/registered/unit/models/test_mistral3_vision_feature.py
@@ -0,0 +1,109 @@
+"""Pixtral adaptors should not ask the vision tower for every layer to read one.
+The tower materialises one hidden-state tensor per layer when hidden states are
+requested, ~49x the tensor the model actually consumes. These tests pin that the
+final-layer case takes the cheap path and that both paths agree, for each
+adaptor that reads the Pixtral tower this way.
+"""
diff -- python/sglang/srt/models/mistral.py
@@ -115,16 +115,22 @@ def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
+        # Requesting hidden states materialises one tensor per layer (~1.8 GiB per
+        # 1540px image); the plain forward returns the same tensor as the last entry.
+        last_layer_only = self.vision_feature_layer == -1
-            image_outputs = self.vision_tower(
-                pixel_values, image_sizes, output_hidden_states=True
-            )
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_mistral3_vision_feature.py` added +109/-0
  - runtime: `python/sglang/srt/models/mistral.py` modified +12/-6
- Risk and verification: The diff ships test coverage in `test/registered/unit/models/test_mistral3_vision_feature.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #45656 - [Fix] mistral3: Subclass LlavaForConditionalGeneration instead of wrapping it

- Link: https://github.com/sgl-project/sglang/pull/45656
- Status/date: merged / 2026-10-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mistral.py`, `test/registered/unit/models/test_mistral3_vision_feature.py`; associated commits `4542fc8f598e`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 3 files, +125/-27, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_mistral3_vision_feature.py` modified +107/-1 (108 lines); `python/sglang/srt/models/mistral.py` modified +15/-25 (40 lines).
- Code diff details:
  - `test/registered/unit/models/test_mistral3_vision_feature.py` modified +107/-1 (108 lines)
  - `python/sglang/srt/models/mistral.py` modified +15/-25 (40 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_mistral3_vision_feature.py` modified +107/-1
  - runtime: `python/sglang/srt/models/mistral.py` modified +15/-25
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_mistral3_vision_feature.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #49680 - [Fix] mistral_eagle: Use mm_input_embeds in the draft's prefill for multimodal requests

- Link: https://github.com/sgl-project/sglang/pull/49680
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mistral_eagle.py`, `python/sglang/srt/models/mistral_large_3_eagle.py`, `test/registered/unit/models/test_mistral_eagle_mm_embed.py`; associated commits `f7b44543ffe8`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 3 files, +180/-2, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_mistral_eagle_mm_embed.py` added +153/-0 (153 lines); `python/sglang/srt/models/mistral_eagle.py` modified +14/-1 (15 lines); `python/sglang/srt/models/mistral_large_3_eagle.py` modified +13/-1 (14 lines).
- Code diff details:
  - `test/registered/unit/models/test_mistral_eagle_mm_embed.py` added +153/-0 (153 lines)
  - `python/sglang/srt/models/mistral_eagle.py` modified +14/-1 (15 lines)
  - `python/sglang/srt/models/mistral_large_3_eagle.py` modified +13/-1 (14 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_mistral_eagle_mm_embed.py` added +153/-0
  - runtime: `python/sglang/srt/models/mistral_eagle.py` modified +14/-1; `python/sglang/srt/models/mistral_large_3_eagle.py` modified +13/-1
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_mistral_eagle_mm_embed.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #47271 - [Feat] Mistral-Large-4: add model support

- Status/date: merged / 2026-12-07T14:36:49Z

The release has a Pixtral vision host, sparse MLA and a bundled DSpark head. SGLang must load Mistral-native consolidated shards and keep a single writer for each shared latent KV row. Layer 35 supplies nine later layers, 39 through 71 in steps of four. A consumer still computes its own query and attends to the provider's row. Its local latent placeholder must never overwrite that row. The allocator and the memory-size calculation use the same layer flags.

```python
if self.save_kv_cache:
    latent_cache = self.kv_a_proj_with_mqa(hidden_states)[0]
```

Reviewed the native checkpoint/tokenizer selection, Pixtral processor, model and draft loaders, DSA attention, KV-pool sizing, backend checks and regression tests. Exercise cold prompts and cache hits with the same answers and keep providers with consumers when partitioning layers. The upstream NVFP4 TP4 run used BF16 KV and reported two full GSM8K seeds with 96.89% and 97.04% accuracy. The PR identifies AMD serving and FP8-KV Mistral shared-KV ragged prefill as separate validation work. [Full diff, 6,219 lines in 66 files, +3,867/−267](https://github.com/sgl-project/sglang/pull/47271/files) · [Attention and loader](https://github.com/sgl-project/sglang/blob/cb342085b159fc20efd112958d7a9728c3c84db2/python/sglang/srt/models/mistral_large_4.py) · [Upstream test conditions](https://github.com/sgl-project/sglang/pull/47271).

### PR #56973 - [Fix] sgl-router: honor Mistral thinking on /v1/messages

- Link: https://github.com/sgl-project/sglang/pull/56973
- Status/date: merged / 2026-12-12
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/hf_transformers/mistral_utils.py`; associated commits `d1598dfe2419`
- Generated inventory (not a manual audit): GitHub files API, 16 files, +310/-83, 747 patch lines available.

- `python/sglang/srt/hf_transformers/mistral_utils.py` modified +12/-3 (15 lines); hunks: -921,15 +921,24 @@ def check_mistral_common_reasoning_effort(reasoning_effort...; symbols: check_mistral_common_reasoning_effort, mistral_common_default_reasoning_effort, _mistral_common_effort_setting, mistral_common_supports_thinking

```diff
diff -- python/sglang/srt/hf_transformers/mistral_utils.py
@@ -921,15 +921,24 @@ def check_mistral_common_reasoning_effort(reasoning_effort) -> None:
-def mistral_common_default_reasoning_effort(tokenizer) -> Optional[str]:
-    """The effort mistral-common renders when a request leaves it unset."""
+def _mistral_common_effort_setting(tokenizer):
-    default = getattr(getattr(builder, "reasoning_effort", None), "default", None)
+    return getattr(builder, "reasoning_effort", None)
+def mistral_common_supports_thinking(tokenizer) -> bool:
```

### PR #58617 - [Fix] multimodal: Build a PixtralProcessor for bare-tekken Mistral3 checkpoints

- Link: https://github.com/sgl-project/sglang/pull/58617
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/hf_transformers/mistral_utils.py`, `test/registered/unit/multimodal/test_mistral3_bare_tekken_processor.py`; associated commits `eee7a35d0e32`
- Generated inventory (not a manual audit): GitHub files API, 3 files, +121/-2, 152 patch lines available.

- `test/registered/unit/multimodal/test_mistral3_bare_tekken_processor.py` added +99/-0 (99 lines); hunks: -0,0 +1,99; symbols: _mistral3_config, _tiny_tokenizer, TestMistral3BareTekkenProcessor, _load
- `python/sglang/srt/hf_transformers/mistral_utils.py` modified +3/-2 (5 lines); hunks: -804,7 +804,7 @@ def load_mistral_config(; -816,7 +816,8 @@ def wrap_as_pixtral(processor, config):; symbols: load_mistral_config, wrap_as_pixtral

```diff
diff -- test/registered/unit/multimodal/test_mistral3_bare_tekken_processor.py
@@ -0,0 +1,99 @@
+"""Bare-tekken Mistral3 checkpoints get a PixtralProcessor built from config.json.
+Repos such as ``mistralai/Mistral-Small-3.2-24B-Instruct-2506`` ship tekken.json
+and params.json but no preprocessor_config.json / processor_config.json, so
+``AutoProcessor.from_pretrained`` raises OSError ("Can't load image processor")
+and the server never starts. The fallback wraps the tokenizer as a
+PixtralProcessor using the vision patch/image size and the top-level
diff -- python/sglang/srt/hf_transformers/mistral_utils.py
@@ -804,7 +804,7 @@ def load_mistral_config(
-def wrap_as_pixtral(processor, config):
+def wrap_as_pixtral(processor, config, spatial_merge_size: Optional[int] = None):
@@ -816,7 +816,8 @@ def wrap_as_pixtral(processor, config):
-    spatial_merge_size = getattr(vision_config, "spatial_merge_size", 1)
+    if spatial_merge_size is None:
+        spatial_merge_size = getattr(vision_config, "spatial_merge_size", 1)
```

### PR #59462 - [Doc] cookbook: Add Mistral 5 (Nano and Flash) deployment cookbook

- Link: https://github.com/sgl-project/sglang/pull/59462
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Mistral/Mistral-5.mdx`, `docs/src/snippets/configs/mistralai/mistral-5-benchmarks.jsx`, `docs/src/snippets/configs/mistralai/mistral-5.jsx`, `python/sglang/cli/_commands/mistralai--NemoChonk-Flash-422B-A24B-Preview.json`, `python/sglang/cli/_commands/mistralai--NemoChonk-Nano-95B-A7B-Preview.json`; associated commits `0b94cf75c00d`
- Generated inventory (not a manual audit): GitHub files API, 11 files, +990/-5, 1068 patch lines available.

- `docs/src/snippets/configs/mistralai/mistral-5.jsx` added +438/-0 (438 lines); hunks: -0,0 +1,438
- `docs/src/snippets/configs/mistralai/mistral-5-benchmarks.jsx` added +122/-0 (122 lines); hunks: -0,0 +1,122
- `docs/cookbook/autoregressive/Mistral/Mistral-5.mdx` added +399/-0 (399 lines); hunks: -0,0 +1,399; symbols: binary_search
- `python/sglang/cli/_commands/mistralai--NemoChonk-Flash-422B-A24B-Preview.json` added +10/-0 (10 lines); hunks: -0,0 +1,10
- `python/sglang/cli/_commands/mistralai--NemoChonk-Nano-95B-A7B-Preview.json` added +10/-0 (10 lines); hunks: -0,0 +1,10

```diff
diff -- docs/src/snippets/configs/mistralai/mistral-5.jsx
@@ -0,0 +1,438 @@
+export const config = {
+  modelName: "Mistral 5",
+  supportedHardware: ["gb300", "b300", "b200", "h200"],
+  variants: [
+    { id: "nano",  label: "Nano",  subtitle: "95B / 7B active" },
+    { id: "flash", label: "Flash", subtitle: "422B / 24B active" },
diff -- docs/src/snippets/configs/mistralai/mistral-5-benchmarks.jsx
@@ -0,0 +1,122 @@
+// Mistral 5 per-cell benchmark numbers, keyed by the same `match` tuple as
+// mistral-5.jsx cells. Speed convention: TTFT/TPOT are medians (P50);
+// tokens_per_sec_per_gpu is total (input+output) tok/s/GPU = output_tok_s / gpus * (isl + osl) / osl.
+// Measured on single-node 4x NVIDIA GB300 (zero-flag default fp8_e4m3 KV) & 8x NVIDIA B300 (SM103a) with flashinfer 0.7.7 and zero custom env vars.
+export const benchmarks = [
+  {
diff -- docs/cookbook/autoregressive/Mistral/Mistral-5.mdx
@@ -0,0 +1,399 @@
```

### PR #60501 - [Feat] mistral_large_5: Support Mistral 5 (Nano & Flash) on Nemotron Shortcut with Sparse MQA, MX experts & fused kernels

- Link: https://github.com/sgl-project/sglang/pull/60501
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/configs/mistral_large_5.py`, `python/sglang/srt/hf_transformers/mistral_utils.py`, `python/sglang/srt/layers/quantization/mistral5_mx.py`, `python/sglang/srt/models/mistral_large_5.py`, `python/sglang/srt/models/mistral_large_5_indexer.py`; associated commits `aad36da29349`
- Generated inventory (not a manual audit): GitHub files API, 37 files, +5198/-125, 6082 patch lines available.

- `python/sglang/srt/models/mistral_large_5.py` added +537/-0 (537 lines); hunks: -0,0 +1,537; symbols: quantize_mxfp8, _householder_major, gdp_fused_weights, MistralLarge5WeightMapper
- `python/sglang/srt/configs/mistral_large_5.py` added +407/-0 (407 lines); hunks: -0,0 +1,407; symbols: MistralLarge5TextConfig, __init__, MistralLarge5Config, get_text_config
- `python/sglang/srt/layers/quantization/mistral5_mx.py` added +139/-0 (139 lines); hunks: -0,0 +1,139; symbols: Mistral5MxConfig, __init__, get_name, get_supported_act_dtypes
- `python/sglang/srt/models/mistral_large_5_indexer.py` added +116/-0 (116 lines); hunks: -0,0 +1,116; symbols: MistralLarge5Indexer, __init__, forward
- `python/sglang/srt/hf_transformers/mistral_utils.py` modified +7/-0 (7 lines); hunks: -14,6 +14,10; -29,6 +33,9 @@ def adapt_config_dict(; symbols: adapt_config_dict

```diff
diff -- python/sglang/srt/models/mistral_large_5.py
@@ -0,0 +1,537 @@
+# Copyright 2026 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
diff -- python/sglang/srt/configs/mistral_large_5.py
@@ -0,0 +1,407 @@
+# Copyright 2026 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
diff -- python/sglang/srt/layers/quantization/mistral5_mx.py
@@ -0,0 +1,139 @@
```

### PR #60502 - [Perf] mistral_large_5: Enable text prefill BCG and Sparse MQA draft-extend CUDA graphs

- Link: https://github.com/sgl-project/sglang/pull/60502
- Status/date: merged / 2026-12-25
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mistral_large_5.py`; associated commits `03ed041519f9`
- Generated inventory (not a manual audit): GitHub files API, 11 files, +130/-80, 355 patch lines available.

- `python/sglang/srt/models/mistral_large_5.py` modified +4/-14 (18 lines); hunks: -44,13 +44,14; -371,19 +372,8 @@ def forward(; symbols: forward, load_weights

```diff
diff -- python/sglang/srt/models/mistral_large_5.py
@@ -44,13 +44,14 @@
-from sglang.srt.managers.mm_utils import general_mm_embed_routine, pad_mm_tokens
+from sglang.srt.managers.mm_utils import pad_mm_tokens
+    forward_shortcut_generation,
@@ -371,19 +372,8 @@ def forward(
-        if self.has_vision and input_embeds is None:
-            hidden_states = general_mm_embed_routine(
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
