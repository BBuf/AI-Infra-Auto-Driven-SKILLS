# vLLM ShieldGemma 2 Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `tests/models/multimodal/pooling/test_shieldgemma2.py` | [#68447](https://github.com/vllm-project/vllm/pull/68447) |
| `vllm/model_executor/models/shieldgemma2.py` | [#68447](https://github.com/vllm-project/vllm/pull/68447) |
| `vllm/transformers_utils/chat_templates/template_shieldgemma2.jinja` | [#68447](https://github.com/vllm-project/vllm/pull/68447) |

## PR Coverage Summary

- Git timeline checked through [5f121cffb499](https://github.com/vllm-project/vllm/commit/5f121cffb49909094ea8bc34ed6523656296afb0) on 2026-12-12
- Git-traced PRs: 1
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 1
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-11-20 | [#68447](https://github.com/vllm-project/vllm/pull/68447) | merged | [Model] Add native ShieldGemma 2 support for /classify | `tests/models/multimodal/pooling/test_shieldgemma2.py`, `vllm/model_executor/models/shieldgemma2.py`, `vllm/transformers_utils/chat_templates/template_shieldgemma2.jinja` |

## Per-PR Diff Audit Cards

### PR #68447 - [Model] Add native ShieldGemma 2 support for /classify

- Link: https://github.com/vllm-project/vllm/pull/68447
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/pooling/test_shieldgemma2.py`, `vllm/model_executor/models/shieldgemma2.py`, `vllm/transformers_utils/chat_templates/template_shieldgemma2.jinja`; associated commits `0fda86a35419`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +254/-2, 329 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/pooling/test_shieldgemma2.py` added +133/-0 (133 lines); hunks: -0,0 +1,133; symbols: render_prompt, load_hub_template, test_template_is_registered_over_the_hub_template, test_template_is_hub_template_plus_one_bos, touching `render_prompt, load_hub_template, test_template_is_registered_over_the_hub_template`; `vllm/model_executor/models/shieldgemma2.py` added +56/-0 (56 lines); hunks: -0,0 +1,56; symbols: ShieldGemma2ProcessingInfo, get_hf_config, ShieldGemma2ForImageClassification, touching `ShieldGemma2ProcessingInfo, get_hf_config, ShieldGemma2ForImageClassification`; `vllm/transformers_utils/chat_templates/template_shieldgemma2.jinja` added +33/-0 (33 lines); hunks: -0,0 +1,33.
- Code diff details:
  - `tests/models/multimodal/pooling/test_shieldgemma2.py` added +133/-0 (133 lines); hunks: -0,0 +1,133; symbols: render_prompt, load_hub_template, test_template_is_registered_over_the_hub_template, test_template_is_hub_template_plus_one_bos
  - `vllm/model_executor/models/shieldgemma2.py` added +56/-0 (56 lines); hunks: -0,0 +1,56; symbols: ShieldGemma2ProcessingInfo, get_hf_config, ShieldGemma2ForImageClassification
  - `vllm/transformers_utils/chat_templates/template_shieldgemma2.jinja` added +33/-0 (33 lines); hunks: -0,0 +1,33
- Key code excerpts:

```diff
diff -- tests/models/multimodal/pooling/test_shieldgemma2.py
@@ -0,0 +1,133 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import jinja2
+import pytest
+import requests
+from transformers import ShieldGemma2Config
diff -- vllm/model_executor/models/shieldgemma2.py
@@ -0,0 +1,56 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""ShieldGemma 2 (google/shieldgemma-2-*) served natively as a classifier.
+The original checkpoint is a Gemma3 VLM whose answer is the logits of the
+"Yes" and "No" tokens at the last position. A two-way softmax over those two
+logits equals sigmoid((lm_head[Yes] - lm_head[No]) . h), so the model is a
diff -- vllm/transformers_utils/chat_templates/template_shieldgemma2.jinja
@@ -0,0 +1,33 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/pooling/test_shieldgemma2.py` added +133/-0
  - runtime: `vllm/model_executor/models/shieldgemma2.py` added +56/-0; `vllm/transformers_utils/chat_templates/template_shieldgemma2.jinja` added +33/-0
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/pooling/test_shieldgemma2.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
