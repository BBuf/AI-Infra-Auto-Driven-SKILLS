# SGLang Nemotron 3.5 Decision Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/cookbook/autoregressive/NVIDIA/Nemotron3.5-Decision.mdx` | [#51364](https://github.com/sgl-project/sglang/pull/51364), [#51365](https://github.com/sgl-project/sglang/pull/51365), [#51732](https://github.com/sgl-project/sglang/pull/51732) |
| `docs/src/snippets/configs/nvidia/nemotron-3.5-decision.jsx` | [#51364](https://github.com/sgl-project/sglang/pull/51364) |
| `python/sglang/cli/_commands/nvidia--NVIDIA-Nemotron-3.5-Decision-8B-BF16.json` | [#51364](https://github.com/sgl-project/sglang/pull/51364) |
| `python/sglang/srt/arg_groups/model_overrides/nemotron_decision.py` | [#51364](https://github.com/sgl-project/sglang/pull/51364), [#51732](https://github.com/sgl-project/sglang/pull/51732) |
| `python/sglang/srt/configs/nemotron_decision.py` | [#51364](https://github.com/sgl-project/sglang/pull/51364), [#51732](https://github.com/sgl-project/sglang/pull/51732) |
| `python/sglang/srt/entrypoints/systemone/nemotron_decision.py` | [#51364](https://github.com/sgl-project/sglang/pull/51364), [#51732](https://github.com/sgl-project/sglang/pull/51732) |
| `python/sglang/srt/models/nemotron_decision.py` | [#51364](https://github.com/sgl-project/sglang/pull/51364), [#51732](https://github.com/sgl-project/sglang/pull/51732), [#56084](https://github.com/sgl-project/sglang/pull/56084) |
| `test/manual/prefill_only/test_nemotron_decision.py` | [#51364](https://github.com/sgl-project/sglang/pull/51364) |
| `test/manual/prefill_only/test_nemotron_decision_lora.py` | [#51365](https://github.com/sgl-project/sglang/pull/51365) |
| `test/manual/prefill_only/test_nemotron_decision_packing.py` | [#51732](https://github.com/sgl-project/sglang/pull/51732) |
| `test/registered/kernels/ops/attention/test_nemotron_decision_packing.py` | [#51732](https://github.com/sgl-project/sglang/pull/51732) |
| `test/registered/unit/entrypoints/systemone/test_nemotron_decision.py` | [#51364](https://github.com/sgl-project/sglang/pull/51364), [#51732](https://github.com/sgl-project/sglang/pull/51732) |
| `test/registered/unit/managers/test_nemotron_decision_admission.py` | [#51364](https://github.com/sgl-project/sglang/pull/51364), [#51365](https://github.com/sgl-project/sglang/pull/51365) |

## PR Coverage Summary

- Git timeline checked through [c062b3f132ff](https://github.com/sgl-project/sglang/commit/c062b3f132ff57d21990a5b62f0f9f336ebe11a2) on 2026-12-12
- Git-traced PRs: 4
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 4
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-12-07 | [#51364](https://github.com/sgl-project/sglang/pull/51364) | merged | [Feat] nemotron-decision: Add Nemotron Decision 8B support | `test/registered/unit/entrypoints/systemone/test_nemotron_decision.py`, `python/sglang/srt/entrypoints/systemone/nemotron_decision.py`, `python/sglang/srt/configs/nemotron_decision.py` |
| 2026-12-07 | [#56084](https://github.com/sgl-project/sglang/pull/56084) | merged | [Refactor] model_loader: Move WeightsMapper and AutoWeightsLoader out of models/utils.py | `python/sglang/srt/models/nemotron_decision.py` |
| 2026-12-11 | [#51365](https://github.com/sgl-project/sglang/pull/51365) | merged | [Feat] nemotron-decision: Support LoRA adapters | `test/manual/prefill_only/test_nemotron_decision_lora.py`, `docs/cookbook/autoregressive/NVIDIA/Nemotron3.5-Decision.mdx`, `test/registered/unit/managers/test_nemotron_decision_admission.py` |
| 2026-12-12 | [#51732](https://github.com/sgl-project/sglang/pull/51732) | merged | [Feat] nemotron-decision: Add shared-state packing | `test/registered/unit/entrypoints/systemone/test_nemotron_decision.py`, `python/sglang/srt/models/nemotron_decision.py`, `python/sglang/srt/configs/nemotron_decision.py` |

## Per-PR Diff Audit Cards

### PR #51364 - [Feat] nemotron-decision: Add Nemotron Decision 8B support

- Status/date: merged / 2026-12-07 09:04:47 UTC
- The full patch spans 34 files and 3,996 diff lines (+3,279/−35). The first-parent trace reaches merge commit `2a5c7a9c741a`. [PR and validation report](https://github.com/sgl-project/sglang/pull/51364) · [Full diff](https://github.com/sgl-project/sglang/pull/51364/files)

Nemotron 3.5 Decision 8B answers typed questions by scoring vocabulary labels at a single trailing mask. A chat prompt or a causal read changes what the trained head sees. `NemotronForDecision` reuses Ministral3, switches each local layer to encoder-only attention and uses the original training window for query scaling. The loader maps `encoder.` to `model.` and `diffusion_head.` to `lm_head.`. The fused QKV and gate/up projections retain the per-layer NVFP4 or FP8 layout from the checkpoint. [Model wrapper](https://github.com/sgl-project/sglang/blob/71f4cf9dd5ab17dc7ea796b7740bf803cfe2efd4/python/sglang/srt/models/nemotron_decision.py) · [Ministral3 attention](https://github.com/sgl-project/sglang/blob/71f4cf9dd5ab17dc7ea796b7740bf803cfe2efd4/python/sglang/srt/models/ministral3.py)

```python
layer.self_attn.attn.attn_type = AttentionType.ENCODER_ONLY
```

Both `/v1/systemone` and `/v1/decisions` use the same checkpoint encoder. It loads `decision_template.jinja` and `decision.json` at the model revision, escapes literal control-token strings in JSON, inserts the configured state separator and checks that each candidate label is one distinct token. The boolean view reverses the trained false/true label order for yes/no. The scoring call returns token log probabilities. Per-question calibration rescales the candidate distribution, while label mass sums the original label probabilities across the full vocabulary. Compare prompt IDs, label IDs, normalized probabilities and mass on the same request through both APIs. [Encoder](https://github.com/sgl-project/sglang/blob/71f4cf9dd5ab17dc7ea796b7740bf803cfe2efd4/python/sglang/srt/entrypoints/systemone/nemotron_decision.py) · [Scoring caller](https://github.com/sgl-project/sglang/blob/71f4cf9dd5ab17dc7ea796b7740bf803cfe2efd4/python/sglang/srt/entrypoints/openai/serving_decisions.py) · [System One caller](https://github.com/sgl-project/sglang/blob/71f4cf9dd5ab17dc7ea796b7740bf803cfe2efd4/python/sglang/srt/entrypoints/systemone/serving.py)

Each question needs its entire prompt in one prefill. SGLang disables chunking and radix reuse. With automatic memory sizing, GPUs with at least 60 GiB get a default ceiling of 131,072 tokens. Smaller or unknown devices and an explicit static memory fraction default to 16,384. The checkpoint, server and scheduler may impose a lower limit. On this revision shared-state packing is rejected. The tokenizer manager checks admission before truncation, including direct embedding inputs and session requests. [Budget and overrides](https://github.com/sgl-project/sglang/blob/71f4cf9dd5ab17dc7ea796b7740bf803cfe2efd4/python/sglang/srt/arg_groups/model_overrides/nemotron_decision.py) · [Request admission](https://github.com/sgl-project/sglang/blob/71f4cf9dd5ab17dc7ea796b7740bf803cfe2efd4/python/sglang/srt/managers/tokenizer_manager.py)

The upstream manual serving test launches with a 16,384-token limit and exercises concurrent requests, a wide candidate set and invalid requests followed by a valid read. Unit tests cover calibration independently of label mass, and the loader test inspects the fused weight dtype and packed width. The PR author's separate 131,072-token runs establish admission at those configurations. The long-context marker check returned one of three expected answers, including on the Transformers reference. [Serving cases](https://github.com/sgl-project/sglang/blob/71f4cf9dd5ab17dc7ea796b7740bf803cfe2efd4/test/manual/prefill_only/test_nemotron_decision.py) · [Encoder tests](https://github.com/sgl-project/sglang/blob/71f4cf9dd5ab17dc7ea796b7740bf803cfe2efd4/test/registered/unit/entrypoints/systemone/test_nemotron_decision.py) · [Mixed-precision loader test](https://github.com/sgl-project/sglang/blob/71f4cf9dd5ab17dc7ea796b7740bf803cfe2efd4/test/registered/unit/model_loader/test_modelopt_loader.py)

### PR #56084 - [Refactor] model_loader: Move WeightsMapper and AutoWeightsLoader out of models/utils.py

- Status/date: merged / 2026-12-07T22:50:30Z

Weight-name mapping and automatic loading were imported from the models package by loaders and model implementations. Their common home is now model_loader.auto_loader; the changed checkpoint classes import the shared implementation there. Check importability and a load with remapped names. This refactor alone establishes no change in serving speed.

`from sglang.srt.model_loader.auto_loader import WeightsMapper` · [Changed source: `python/sglang/srt/layers/quantization/base_config.py`](https://github.com/sgl-project/sglang/blob/ff9b508f36b3d6ab5a26ec63e902e2a2389325a5/python/sglang/srt/layers/quantization/base_config.py) · [Full patch, 1,231 lines, 42 files, +290/−286](https://github.com/sgl-project/sglang/pull/56084/files)

### PR #51365 - [Feat] nemotron-decision: Support LoRA adapters

- Link: https://github.com/sgl-project/sglang/pull/51365
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/NVIDIA/Nemotron3.5-Decision.mdx`, `test/manual/prefill_only/test_nemotron_decision_lora.py`, `test/registered/unit/managers/test_nemotron_decision_admission.py`; associated commits `5892a3c24a8b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +644/-13, 916 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/manual/prefill_only/test_nemotron_decision_lora.py` added +362/-0 (362 lines); hunks: -0,0 +1,362; symbols: make_adapter, merge_adapter, reference_hidden, prepare_cases, touching `make_adapter, merge_adapter, reference_hidden`; `docs/cookbook/autoregressive/NVIDIA/Nemotron3.5-Decision.mdx` modified +14/-0 (14 lines); hunks: -211,3 +211,17 @@ Captured on one H100. Probabilities can vary with hardware...; `test/registered/unit/managers/test_nemotron_decision_admission.py` modified +9/-0 (9 lines); hunks: -61,6 +61,15 @@ def test_single_read_limit_does_not_truncate_or_generate_an_i...; symbols: test_single_read_limit_does_not_truncate_or_generate_an_invalid_second_token, touching `test_single_read_limit_does_not_truncate_or_generate_an_invalid_second_token`; `python/sglang/srt/entrypoints/openai/serving_decisions.py` modified +9/-1 (10 lines); hunks: -210,7 +210,7 @@ def _validate_server(self, model: str) -> Optional[str]:; -434,6 +434,7 @@ async def _score(; symbols: _validate_server, _score, _handle_non_streaming_request, touching `_validate_server, _score, _handle_non_streaming_request`.
- Code diff details:
  - `test/manual/prefill_only/test_nemotron_decision_lora.py` added +362/-0 (362 lines); hunks: -0,0 +1,362; symbols: make_adapter, merge_adapter, reference_hidden, prepare_cases
  - `docs/cookbook/autoregressive/NVIDIA/Nemotron3.5-Decision.mdx` modified +14/-0 (14 lines); hunks: -211,3 +211,17 @@ Captured on one H100. Probabilities can vary with hardware...
  - `test/registered/unit/managers/test_nemotron_decision_admission.py` modified +9/-0 (9 lines); hunks: -61,6 +61,15 @@ def test_single_read_limit_does_not_truncate_or_generate_an_i...; symbols: test_single_read_limit_does_not_truncate_or_generate_an_invalid_second_token
  - `python/sglang/srt/entrypoints/openai/serving_decisions.py` modified +9/-1 (10 lines); hunks: -210,7 +210,7 @@ def _validate_server(self, model: str) -> Optional[str]:; -434,6 +434,7 @@ async def _score(; symbols: _validate_server, _score, _handle_non_streaming_request
  - `python/sglang/srt/entrypoints/systemone/serving.py` modified +6/-0 (6 lines); hunks: -448,6 +448,11 @@ async def _handle_non_streaming_request(; -456,6 +461,7 @@ async def _handle_non_streaming_request(; symbols: _handle_non_streaming_request
- Key code excerpts:

```diff
diff -- test/manual/prefill_only/test_nemotron_decision_lora.py
@@ -0,0 +1,362 @@
+import gc
+import json
+import os
+import tempfile
+import unittest
+from concurrent.futures import ThreadPoolExecutor
diff -- docs/cookbook/autoregressive/NVIDIA/Nemotron3.5-Decision.mdx
@@ -211,3 +211,17 @@ Captured on one H100. Probabilities can vary with hardware and numerical backend
+## 4. LoRA adapters
+Start the server with an adapter directory:
+'''bash Command
+sglang serve \
+  --model-path nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 \
+  --lora-paths task=/path/to/adapter
diff -- test/registered/unit/managers/test_nemotron_decision_admission.py
@@ -61,6 +61,15 @@ def test_single_read_limit_does_not_truncate_or_generate_an_invalid_second_token
```

- Extracted files (not manually reviewed):
  - tests: `test/manual/prefill_only/test_nemotron_decision_lora.py` added +362/-0; `test/registered/unit/managers/test_nemotron_decision_admission.py` modified +9/-0
  - docs: `docs/cookbook/autoregressive/NVIDIA/Nemotron3.5-Decision.mdx` modified +14/-0
  - runtime: `python/sglang/srt/entrypoints/openai/serving_decisions.py` modified +9/-1; `python/sglang/srt/entrypoints/systemone/serving.py` modified +6/-0; `python/sglang/srt/managers/tokenizer_manager_score_mixin.py` modified +6/-0; `python/sglang/srt/entrypoints/openai/serving_score.py` modified +2/-0; `python/sglang/srt/managers/tokenizer_manager.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/manual/prefill_only/test_nemotron_decision_lora.py`, `test/registered/unit/managers/test_nemotron_decision_admission.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #51732 - [Feat] nemotron-decision: Add shared-state packing

- Link: https://github.com/sgl-project/sglang/pull/51732
- Status/date: merged / 2026-12-12
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/NVIDIA/Nemotron3.5-Decision.mdx`, `python/sglang/srt/arg_groups/model_overrides/nemotron_decision.py`, `python/sglang/srt/configs/nemotron_decision.py`, `python/sglang/srt/entrypoints/systemone/nemotron_decision.py`, `python/sglang/srt/models/nemotron_decision.py` and 8 files; associated commits `9583316f64cd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 26 files, +1969/-68, 2483 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/entrypoints/systemone/test_nemotron_decision.py` modified +235/-1 (236 lines); hunks: -24,6 +24,7; -278,6 +279,79 @@ def test_attention_layout_rejects_unknown_modes_and_missing...; symbols: test_attention_layout_rejects_unknown_modes_and_missing_separator, test_separator_packing_keeps_each_question_private_when_groups_split, test_packing_rejects_a_mismatched_boundary_instead_of_falling_back, test_read_kwargs_are_validated_on_both_apis, touching `test_attention_layout_rejects_unknown_modes_and_missing_separator, test_separator_packing_keeps_each_question_private_when_groups_split, test_packing_rejects_a_mismatched_boundary_instead_of_falling_back`; `python/sglang/srt/models/nemotron_decision.py` modified +212/-5 (217 lines); hunks: -2,9 +2,152; -16,19 +159,83 @@ class NemotronForDecision(Ministral3ForCausalLM):; symbols: _expand_ranges, PackedDecisionAttention, __init__, prepare, touching `_expand_ranges, PackedDecisionAttention, __init__`; `python/sglang/srt/configs/nemotron_decision.py` modified +102/-3 (105 lines); hunks: -2,14 +2,26; -33,6 +45,13 @@ def is_nemotron_decision(config: PretrainedConfig) -> bool:; symbols: resolved_architecture, is_nemotron_decision, nemotron_decision_state_end_token_id, nemotron_decision_attention_layout, touching `resolved_architecture, is_nemotron_decision, nemotron_decision_state_end_token_id`; `python/sglang/srt/entrypoints/systemone/nemotron_decision.py` modified +63/-6 (69 lines); hunks: -1,7 +1,7; -11,20 +11,27; symbols: NemotronDecisionEncoder, __init__, touching `NemotronDecisionEncoder, __init__`.
- Code diff details:
  - `test/registered/unit/entrypoints/systemone/test_nemotron_decision.py` modified +235/-1 (236 lines); hunks: -24,6 +24,7; -278,6 +279,79 @@ def test_attention_layout_rejects_unknown_modes_and_missing...; symbols: test_attention_layout_rejects_unknown_modes_and_missing_separator, test_separator_packing_keeps_each_question_private_when_groups_split, test_packing_rejects_a_mismatched_boundary_instead_of_falling_back, test_read_kwargs_are_validated_on_both_apis
  - `python/sglang/srt/models/nemotron_decision.py` modified +212/-5 (217 lines); hunks: -2,9 +2,152; -16,19 +159,83 @@ class NemotronForDecision(Ministral3ForCausalLM):; symbols: _expand_ranges, PackedDecisionAttention, __init__, prepare
  - `python/sglang/srt/configs/nemotron_decision.py` modified +102/-3 (105 lines); hunks: -2,14 +2,26; -33,6 +45,13 @@ def is_nemotron_decision(config: PretrainedConfig) -> bool:; symbols: resolved_architecture, is_nemotron_decision, nemotron_decision_state_end_token_id, nemotron_decision_attention_layout
  - `python/sglang/srt/entrypoints/systemone/nemotron_decision.py` modified +63/-6 (69 lines); hunks: -1,7 +1,7; -11,20 +11,27; symbols: NemotronDecisionEncoder, __init__
  - `test/manual/prefill_only/test_nemotron_decision_packing.py` added +507/-0 (507 lines); hunks: -0,0 +1,507; symbols: make_packed_fixtures, TestNemotronDecisionPacking, setUpClass, check_case
- Key code excerpts:

```diff
diff -- test/registered/unit/entrypoints/systemone/test_nemotron_decision.py
@@ -24,6 +24,7 @@
+from sglang.srt.runtime_context import get_context, override_platform
@@ -278,6 +279,79 @@ def test_attention_layout_rejects_unknown_modes_and_missing_separator(self):
+    def test_separator_packing_keeps_each_question_private_when_groups_split(self):
+        from sglang.srt.entrypoints.systemone.nemotron_packing import (
+            pack_decision_prompts,
+        )
diff -- python/sglang/srt/models/nemotron_decision.py
@@ -2,9 +2,152 @@
-from sglang.srt.layers.radix_attention import AttentionType
+import torch
+from sglang.srt.configs.nemotron_decision import nemotron_decision_state_end_token_id
+from sglang.srt.environ import envs
+from sglang.srt.layers.linear import LinearBase
+from sglang.srt.layers.quantization.modelopt_quant import (
diff -- python/sglang/srt/configs/nemotron_decision.py
@@ -2,14 +2,26 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/entrypoints/systemone/test_nemotron_decision.py` modified +235/-1; `test/manual/prefill_only/test_nemotron_decision_packing.py` added +507/-0; `test/registered/kernels/ops/attention/test_nemotron_decision_packing.py` added +431/-0
  - runtime: `python/sglang/srt/models/nemotron_decision.py` modified +212/-5; `python/sglang/srt/configs/nemotron_decision.py` modified +102/-3; `python/sglang/srt/entrypoints/systemone/nemotron_decision.py` modified +63/-6; `python/sglang/srt/arg_groups/model_overrides/nemotron_decision.py` modified +7/-4
  - docs: `docs/cookbook/autoregressive/NVIDIA/Nemotron3.5-Decision.mdx` modified +32/-1
- Risk and verification: The selected diff files include tests in `test/registered/unit/entrypoints/systemone/test_nemotron_decision.py`, `test/manual/prefill_only/test_nemotron_decision_packing.py`, `test/registered/kernels/ops/attention/test_nemotron_decision_packing.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
